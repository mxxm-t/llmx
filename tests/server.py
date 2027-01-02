import concurrent.futures
import contextlib
import http.client
import io
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import unicodedata
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline
import common
import f32
import moe
import mxfp4
import server_mix_tool
import spec_decode
import tensor_split
import threads
from tokenizer import build_byte_vocab

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import server_load  # noqa: E402

# The server of docs/SERVER.md against the CLI on the same file, on synthetic dense and MoE models that need no download and on the real Q8_0 fixture when it is on disk; docs/TESTS.md (Server) lists what each check holds.


class Server:
    # The servers running now, which side_by_side kills when a check fails.
    live = set()

    def __init__(self, model, *extra, automatic=False):
        # The device and cache flags go on the command, not the executable path, which device_args would not recognise; the server then runs where the CLI it is compared with runs.
        # Eight sequences and a pool of the model's context unless the check names its own, since a flag given twice is refused; `automatic` keeps the default pool.
        pool = [] if automatic or "--kv-tokens" in extra else common.pool_args(model)
        args = ["serve", model] + ([] if "--max-seqs" in extra else ["--max-seqs", "8"]) + pool + list(extra)
        command = common.device_args(args, "f32")
        self.requested_dtype = command[command.index("--dtype") + 1] if "--dtype" in command else "auto"
        self.proc, self.port, self.log = common.start_server([common.exe_path()] + command)
        Server.live.add(self)

    def log_lines(self):
        """The log's lines once it holds the line of every request that has ended: a line is queued before its request ends and written by a thread of its own (docs/SERVER.md, The log), so each earlier line is there too."""
        ended = self.get("/v1/health")["requests"]["since_start"]["finished"]
        deadline = time.time() + 120
        while True:
            self.log.seek(0)
            lines = self.log.read().rpartition("\n")[0].splitlines()   # whole lines alone
            if sum(line.startswith("request:") for line in lines) >= ended:
                return lines
            assert time.time() < deadline, "the log holds fewer request lines than the %d requests that ended: %s" % (ended, lines[-20:])
            time.sleep(0.01)

    def get(self, path):
        with urllib.request.urlopen("http://127.0.0.1:%d%s" % (self.port, path), timeout=30) as r:
            result = json.loads(r.read().decode("utf-8"))
        if path == "/v1/health":
            live = result["requests"]["live"]
            assert set(live) == {"sample_elapsed_ms", "limit", "total", "omitted", "items", "work"}, live
            assert live["limit"] == 64 and len(live["items"]) <= 64, live
            assert live["total"] == len(live["items"]) + live["omitted"], live
            assert len({item["id"] for item in live["items"]}) == len(live["items"]), live
            work = live["work"]
            assert set(work) == {"prefilled_tokens", "generated_tokens"}, live
            assert all(isinstance(value, int) and value >= 0 for value in work.values()), live
            for field, item_field in (("prefilled_tokens", "prefilled_tokens"), ("generated_tokens", "published_tokens")):
                assert sum(item[item_field] for item in live["items"]) <= work[field] <= result["work"]["since_start"][field], live
            for item in live["items"]:
                assert set(item) == {"id", "phase", "prompt_tokens", "reused_tokens", "prefilled_tokens", "published_tokens", "elapsed_ms",
                                     "queued_ms", "first_token_ms", "inter_token_ms", "steps", "verifies", "drafted", "kept"}, item
                assert item["verifies"] <= item["steps"] <= item["published_tokens"] and item["kept"] <= item["drafted"], item
                assert isinstance(item["id"], str) and re.fullmatch(r"[!-~]{1,128}", item["id"]), item
                assert item["phase"] in ("queued", "paused", "prefill", "generate"), item
                assert all(isinstance(item[key], int) and item[key] >= 0 for key in
                           ("prompt_tokens", "reused_tokens", "prefilled_tokens", "published_tokens", "elapsed_ms", "queued_ms", "first_token_ms")), item
                # Whole milliseconds: a first token under 1 ms reads 0, so 0 is only required before the first token.
                assert item["inter_token_ms"] >= 0 and (item["published_tokens"] > 0 or item["first_token_ms"] == 0), item
                assert item["reused_tokens"] <= item["prompt_tokens"], item
        return result

    def post(self, path, body, timeout=300):
        """`body` as JSON, or as it is when it is bytes."""
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 500:
                # The reply to a failure of the server names no cause; its log does.
                self.log.seek(0)
                print("server: %s got 500; the server's log ends:\n%s" % (path, self.log.read()[-4000:]), flush=True)
            return e.code, json.loads(e.read().decode("utf-8"))

    def stream(self, path, body):
        """Every SSE data payload, parsed, in order; the end marker is None."""
        return [None if payload == "[DONE]" else json.loads(payload) for payload in self.stream_raw(path, body)]

    def raw(self, path, body):
        """A whole reply's body as the server wrote it, for comparing bytes."""
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.read().decode("utf-8")

    def stream_raw(self, path, body):
        """Every SSE data payload of a stream as the server wrote it, in order."""
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), data=data,
                                     headers={"Content-Type": "application/json"})
        payloads = []
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                line = raw.decode("utf-8").rstrip("\n")
                if line.startswith("data: "):
                    payloads.append(line[6:])
        return payloads

    def open(self, path, body):
        """A POST on a socket of its own, sent whole and left open, for a client that leaves when the test says."""
        s = socket.create_connection(("127.0.0.1", self.port))
        data = json.dumps(body).encode()
        s.sendall(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                  % (path.encode(), len(data)) + data)
        return s

    def together(self, path, bodies, timeout=600):
        """Each body's status and parsed reply, the requests arriving at once: each is sent whole on a socket of its own but for its last byte, then the last bytes back to back.
        Client threads that each open a connection and send their request can arrive far enough apart that one request ends before the next is admitted."""
        socks, lasts = [], []
        try:
            for body in bodies:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=timeout)
                socks.append(s)
                data = json.dumps(body).encode("utf-8")
                request = b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % (path.encode(), len(data)) + data
                s.sendall(request[:-1])
                lasts.append(request[-1:])
            for s, last in zip(socks, lasts):
                s.sendall(last)
            replies = []
            for s in socks:
                r = http.client.HTTPResponse(s)
                r.begin()
                replies.append((r.status, json.loads(r.read().decode("utf-8"))))
            return replies
        finally:
            for s in socks:
                s.close()

    def oversized(self, path):
        """The head and the parsed body of the reply to a POST announcing a body past the size limit, which the server refuses while it reads."""
        s = socket.create_connection(("127.0.0.1", self.port), timeout=30)
        s.sendall(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % (path.encode(), 65 << 20))
        raw = b""
        while True:
            part = s.recv(4096)
            if not part:
                break
            raw += part
        s.close()
        head, _, payload = raw.partition(b"\r\n\r\n")
        return head, json.loads(payload)

    def wait(self, done, what, seconds=5):
        """/v1/health once `done` holds for it, within `seconds`; `what` names the failure otherwise."""
        deadline = time.time() + seconds
        while True:
            health = self.get("/v1/health")
            if done(health):
                return health
            assert time.time() < deadline, "%s: %s" % (what, health)
            time.sleep(0.05)

    def fate(self):
        """For the message of a failed check: whether the server still runs, or how it ended, and the end of its log."""
        try:
            state = "the server ended with %d" % self.proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            state = "the server still runs"
        self.log.seek(0)
        return "%s; its log ends: %s" % (state, self.log.read()[-2000:])

    def close(self):
        Server.live.discard(self)
        common.stop_server(self.proc, self.log)


def check_request_identity(directory):
    """An opening chat chunk identifies its exact live health row, across concurrent requests and server restarts."""
    model = os.path.join(directory, "identity.gguf")
    # The tensor-split fixtures' heads and vocabulary, which a group of two splits whole, since run_group runs this check under a tensor width too.
    config = dict(f32.CONFIG, embedding_length=64, feed_forward_length=128, context_length=8192)
    config.update({"attention.key_length": 32, "attention.head_count": tensor_split.CONFIG["attention.head_count"],
                   "attention.head_count_kv": tensor_split.CONFIG["attention.head_count_kv"]})
    template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    f32.write_model(model, f32.tensors(False, config=config, vocab=tensor_split.VOCAB), template, config=config, tokens=tensor_split.TOKENS)
    previous_ids = set()
    for restart in range(2):
        srv = Server(model, "--threads", "1", "--ubatch", "1", "--max-seqs", "2", "--kv-tokens", "16384")
        connections, responses, ids = [], [], set()
        try:
            for prompt in ("a", "b"):
                conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
                connections.append(conn)
                body = {"messages": [{"role": "user", "content": prompt * 4096}],
                        "max_tokens": 2048, "temperature": 0, "ignore_eos": True, "stream": True}
                conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                response = conn.getresponse()
                responses.append(response)
                assert response.status == 200, response.status
                line = response.readline(4096)
                assert line.startswith(b"data: "), line
                first = json.loads(line[6:])
                assert first["choices"][0]["delta"] == {"role": "assistant", "content": ""}, first
                rid = first.get("id")
                assert "llmx_request_id" not in first, first
                assert isinstance(rid, str) and 1 <= len(rid) <= 128, first
                assert rid not in ids | previous_ids, (restart, rid)
                ids.add(rid)
            srv.wait(lambda h: ids <= {i["id"] for i in h["requests"]["live"]["items"]},
                     "opening identities did not match the concurrent health rows")
            previous_ids.update(ids)
            for response in responses:
                response.close()
            for conn in connections:
                conn.close()
            srv.wait(lambda h: h["requests"]["live"]["total"] == 0, "cancelled identities stayed live", 30)
            body = {"messages": [{"role": "user", "content": "abc"}], "max_tokens": 3, "temperature": 0}
            status, whole = srv.post("/v1/chat/completions", body)
            assert status == 200, whole
            events = srv.stream("/v1/chat/completions", dict(body, stream=True, stream_options={"include_usage": True}))
            chunks = [e for e in events if e and e.get("choices")]
            deltas = [e["choices"][0]["delta"] for e in chunks]
            assert sum("role" in d for d in deltas) == 1, deltas
            assert len({e["id"] for e in chunks}) == 1, chunks
            assert not any("llmx_request_id" in e for e in events if e), events
            assert "".join(d.get("content", "") for d in deltas) == whole["choices"][0]["message"]["content"], events
            assert events[-2]["usage"] == whole["usage"] and events[-1] is None, events
        finally:
            for response in responses:
                response.close()
            for conn in connections:
                conn.close()
            srv.close()


def cli_greedy_text(model, prompt, n, flags=()):
    """What `generate --temp 0` prints between its pp and tg lines, as text, with the f32 cache sides and the flags the server under test is started with."""
    p = common.run_process(["generate", model, prompt, "-n", str(n), "--temp", "0"] + list(flags), cache="f32")
    assert p.returncode == 0, p.stderr
    return common.generate_text(p.stdout).decode("utf-8")


def repaired(raw):
    """The bytes `raw` as the server writes text into JSON: each valid UTF-8 character as it is, and U+FFFD for each byte that starts none."""
    out, i = [], 0
    while i < len(raw):
        for n in (1, 2, 3, 4):
            try:
                ch = raw[i:i + n].decode("utf-8")
            except UnicodeDecodeError:
                continue
            if len(ch) == 1:
                out.append(ch)
                i += n
                break
        else:
            out.append("\ufffd")
            i += 1
    return "".join(out)


def cli_tokenize(model, text):
    """The ids `llmx tokenize` prints for `text`."""
    p = common.run_process(["tokenize", model, text])
    assert p.returncode == 0, p.stderr
    return common.parse_ids(common.cli_stdout(p.stdout).decode("ascii"))


def cli_detokenize(model, ids):
    """The bytes `llmx detokenize` prints for `ids`, without the line feed that ends them, repaired as the server repairs text."""
    p = common.run_process(["detokenize", model, ",".join(map(str, ids))])
    assert p.returncode == 0, p.stderr
    out = common.cli_stdout(p.stdout)
    assert out.endswith(b"\n"), out
    return repaired(out[:-1])


def check_tokenize(srv, model, texts, replies, vocab, chat):
    """/v1/tokenize and /v1/detokenize against `llmx tokenize` and `llmx detokenize`, the load tool's count and the prompts the generating routes read; docs/TESTS.md lists the cases."""
    counts = {}
    for text in texts:
        want = cli_tokenize(model, text)
        counts[text] = len(want)
        # add_special is not read, whatever its value.
        for extra in ({}, {"add_special": False}, {"add_special": True}, {"add_special": 1}):
            status, reply = srv.post("/v1/tokenize", dict({"text": text}, **extra))
            assert status == 200 and reply == {"tokens": want, "count": len(want)}, (text, extra, status, reply, want)
        # The ids decode to the text in NFC, which qwen2 and qwen35 files put it in before splitting.
        status, reply = srv.post("/v1/detokenize", {"tokens": want})
        assert status == 200 and reply == {"text": unicodedata.normalize("NFC", text)}, (text, status, reply)
        if any(ord(ch) > 127 for ch in text):
            for ids in [[i] for i in dict.fromkeys(want)] + [want, want[::-1]]:
                status, reply = srv.post("/v1/detokenize", {"tokens": ids})
                assert status == 200 and reply["text"] == cli_detokenize(model, ids), (text, ids, reply)
    # `vocab` is the output rows /v1/models counts, and the edge the route checks is the tokenizer's, so the CLI must take the id below it and refuse the one at it.
    status, reply = srv.post("/v1/detokenize", {"tokens": [vocab - 1]})
    assert status == 200 and reply["text"] == cli_detokenize(model, [vocab - 1]), reply
    assert common.run_process(["detokenize", model, str(vocab)]).returncode != 0, vocab
    for prompt, generated in replies.items():
        status, reply = srv.post("/v1/tokenize", {"text": prompt})
        assert status == 200 and reply["count"] == generated["prompt_tokens"], (prompt, reply, generated)
        status, reply = srv.post("/v1/detokenize", {"tokens": generated["ids"]})
        assert status == 200 and reply["text"] == generated["text"], (prompt, reply, generated)
    count = server_load.tokenize_route(server_load.Target("http://127.0.0.1:%d" % srv.port), 30)
    assert count is not None and {text: count(text) for text in counts} == counts, counts
    if chat:
        # The chat fixture's cases carried over from the Jinja2 goldens, under the template the fixture pins for this file, as transformers renders them.
        with open(os.path.join(os.path.dirname(__file__), "data", "baseline_chat_template.json"), encoding="utf-8") as f:
            [pinned] = [t for t in json.load(f)["templates"] if any(o.split()[-1] == os.path.basename(model) for o in t["origin"])]
        cases = [case for case in pinned["cases"] if case["name"].startswith("legacy-") and case["generate"]]
        assert len(cases) == 6, [case["name"] for case in cases]
        for case in cases:
            want = cli_tokenize(model, case["expected"])
            status, reply = srv.post("/v1/tokenize", {"messages": case["messages"]})
            assert status == 200 and reply == {"tokens": want, "count": len(want)}, (case, reply, want)
        last = cases[-1]
        status, turn = srv.post("/v1/chat", {"messages": last["messages"], "max_tokens": 4, "temperature": 0})
        assert status == 200 and turn["prompt_tokens"] == len(cli_tokenize(model, last["expected"])), turn
        status, plain = srv.post("/v1/generate", {"prompt": last["expected"], "max_tokens": 4, "temperature": 0})
        assert status == 200 and plain["ids"] == turn["ids"], (plain, turn)
    # Refusals in the native error shape (docs/TESTS.md): a body that is not a JSON object, a mistyped or missing field, an id outside the vocabulary (2^32 past a valid id included), and a body past the size limit.
    refused = [("/v1/tokenize", b"{"), ("/v1/tokenize", b"[]"), ("/v1/tokenize", {}), ("/v1/tokenize", {"text": 5}),
               ("/v1/tokenize", {"text": "a", "messages": [{"role": "user", "content": "a"}]}),
               ("/v1/tokenize", {"messages": []}), ("/v1/tokenize", {"messages": "a"}),
               ("/v1/detokenize", b"{"), ("/v1/detokenize", {}), ("/v1/detokenize", {"tokens": "97"})]
    refused += [("/v1/detokenize", {"tokens": [97, bad]}) for bad in (vocab, -1, 1.5, "97", True, None, 2 ** 32 + 97, 1e300)]
    for path, body in refused:
        status, err = srv.post(path, body)
        assert status == 400 and isinstance(err["error"], str) and err["error"], (path, body, status, err)
    for path in ("/v1/tokenize", "/v1/detokenize"):
        head, err = srv.oversized(path)
        assert head.startswith(b"HTTP/1.1 413") and isinstance(err["error"], str), (path, head, err)


def cli_reply(model, prompt, n, flags):
    """`generate`'s reply with the f32 cache sides: its bytes and the token count of its tg line."""
    p = common.run_process(["generate", model, prompt, "-n", str(n)] + list(flags), cache="f32")
    assert p.returncode == 0, p.stderr
    count = re.findall(rb"^tg: (\d+) tok", common.cli_stdout(p.stdout), re.M)[-1]
    return common.generate_text(p.stdout), int(count)


def cli_chat_reply(model, line, n, flags):
    """`chat`'s reply to one line with an empty system message, as a reply carries it, with the f32 cache sides."""
    p = common.run_process(["chat", model, "--system", "", "-n", str(n)] + list(flags), input=(line + "\n").encode(), cache="f32")
    assert p.returncode == 0, p.stderr
    out = common.cli_stdout(p.stdout)
    banner = b"Chat ready (type your message; Ctrl+C to quit)\n"
    assert out.startswith(banner) and out.endswith(b"\n"), out
    return repaired(out[len(banner):-1])


REQUEST_PASSES = re.compile(r"tok/s, (\d+) steps, (\d+) verifies, (\d+) drafted, (\d+) kept, ([\d.]+) ms a pass, ")


def last_request_passes(srv):
    """The last request line's passes: steps, verifies, drafted, kept and the mean pass in milliseconds."""
    lines = [line for line in srv.log_lines() if line.startswith("request:")]
    assert lines, "no request line"
    m = REQUEST_PASSES.search(lines[-1])
    assert m, lines[-1]
    return [int(x) for x in m.groups()[:4]] + [float(m.group(5))]


def post_ok(srv, path, body):
    status, reply = srv.post(path, body)
    assert status == 200, (path, body, reply)
    return reply


def refuses_ignore_eos(srv):
    """A non-boolean ignore_eos is refused with 400 on every generating route, in the route's error shape."""
    for path in ("/v1/generate", "/v1/chat", "/v1/completions", "/v1/chat/completions"):
        body = {"messages": [{"role": "user", "content": "a"}]} if "chat" in path else {"prompt": "a"}
        for value in ("true", 1, 0, None, [True], {}):
            status, err = srv.post(path, dict(body, max_tokens=2, ignore_eos=value))
            message = err["error"]["message"] if "completions" in path else err["error"]
            assert status == 400 and "ignore_eos" in message, (path, value, status, err)


def alone_and_together(srv, bodies):
    """Each /v1/generate body's ids, alone and then all at once, which must be the same."""
    alone = [post_ok(srv, "/v1/generate", body)["ids"] for body in bodies]
    results = {}
    def worker(i):
        results[i] = srv.post("/v1/generate", bodies[i])
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(bodies))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i, body in enumerate(bodies):
        status, reply = results[i]
        assert status == 200 and reply["ids"] == alone[i], (body, reply, alone[i])


def check_served_ids(name, model, prompts, n=12):
    """Greedy ids served alone, all at once and after a donor of a prompt's first half equal greedy `generate`'s, both on the f32 cache sides; `prompts` are text of single-byte tokens."""
    want = {}
    for text in prompts:
        p = common.run_process(["generate", model, text, "-n", str(n), "--temp", "0", "--ignore-eos", "--verbose"], cache="f32")
        assert p.returncode == 0, "%s: generate failed: %s" % (name, p.stderr.decode("utf-8", "replace"))
        want[text] = [int(i) for i in re.search(rb"^ids:(.*)$", common.cli_stdout(p.stdout), re.M)[1].replace(b",", b" ").split()]
    def body(text, k=n):
        return {"prompt": text, "temperature": 0, "max_tokens": k, "ignore_eos": True}
    srv = Server(model, "--max-seqs", "4")
    try:
        alone_and_together(srv, [body(text) for text in prompts])
        for text in prompts:
            assert post_ok(srv, "/v1/generate", body(text))["ids"] == want[text], (name, text)
    finally:
        srv.close()
    text = max(prompts, key=len)
    srv = Server(model, "--max-seqs", "4")
    try:
        post_ok(srv, "/v1/generate", body(text[:len(text) // 2], 1))
        assert post_ok(srv, "/v1/generate", body(text))["ids"] == want[text], (name, "after a donor", text)
    finally:
        srv.close()
    print("%s: served greedy ids alone, %d at once and after a donor of half a prompt equal the CLI's" % (name, len(prompts)))


# ignore_eos on the synthetic model, whose token b below 256 is the byte b, so the bytes the CLI prints are its ids.
def check_ignore_eos_synthetic(directory):
    """Without ignore_eos a greedy reply ends at the model's end token, and with it the reply runs to its limit, through the CLI and the server alike, greedy and seeded; uncapped, it runs to the context, as the CLI asked for the room its prompt leaves does; requests with and without it give their own ids side by side; a non-boolean value is refused."""
    weights = f32.tensors(True)
    prompt, n = "ab", 12
    ids = list(cli_reply(f32.write_model(os.path.join(directory, "tiny-plain.gguf"), weights), prompt, n, ("--temp", "0"))[0])
    # The end token is the first id from the third on that the reply has not given before, so the reply ends just before it.
    k = next(i for i in range(2, n) if ids[i] not in ids[:i])
    end = ids[k]
    model = f32.write_model(os.path.join(directory, "tiny-end.gguf"), weights, eos_id=end)
    greedy, seeded = ("--temp", "0"), ("--temp", "1", "--seed", "7")
    early, count = cli_reply(model, prompt, n, greedy)
    assert list(early) == ids[:k] and count == k, (early, ids, k)
    full, count = cli_reply(model, prompt, n, greedy + ("--ignore-eos",))
    assert count == len(full) == n and list(full[:k]) == ids[:k] and end not in full, (full, end)
    drawn, count = cli_reply(model, prompt, n, seeded + ("--ignore-eos",))
    assert count == len(drawn) == n and end not in drawn, (drawn, end)
    srv = Server(model)
    try:
        base = {"prompt": prompt, "max_tokens": n}
        for body, want, finish in (({"temperature": 0}, ids[:k], "eos"), ({"temperature": 0, "ignore_eos": False}, ids[:k], "eos"),
                                   ({"temperature": 0, "ignore_eos": True}, list(full), "length"),
                                   ({"temperature": 1, "seed": 7, "ignore_eos": True}, list(drawn), "length")):
            reply = post_ok(srv, "/v1/generate", dict(base, **body))
            assert reply["ids"] == want and reply["finish"] == finish, (body, reply, want)
        events = srv.stream("/v1/generate", dict(base, temperature=0, ignore_eos=True, stream=True))
        assert [e["id"] for e in events if e and "id" in e] == list(full) and events[-2]["finish"] == "length", events[-2:]
        for body, tokens, finish in (({}, k, "stop"), ({"ignore_eos": True}, n, "length")):
            reply = post_ok(srv, "/v1/completions", dict(base, temperature=0, **body))
            assert reply["usage"]["completion_tokens"] == tokens and reply["choices"][0]["finish_reason"] == finish, (body, reply)
        # Uncapped, the reply ends at the end token without ignore_eos and at the 16-token context with it.
        limit = srv.get("/v1/models")["data"][0]["context_length"]
        reply = post_ok(srv, "/v1/completions", {"prompt": prompt, "temperature": 0})
        assert reply["usage"]["completion_tokens"] == k and reply["choices"][0]["finish_reason"] == "stop", reply
        reply = post_ok(srv, "/v1/completions", {"prompt": prompt, "temperature": 0, "ignore_eos": True})
        assert reply["usage"]["total_tokens"] == limit and reply["choices"][0]["finish_reason"] == "length", reply
        # The CLI asked for the room the prompt leaves gives the server's ids and fills the context too.
        room = limit - reply["usage"]["prompt_tokens"]
        filled, count = cli_reply(model, prompt, room, greedy + ("--ignore-eos",))
        capped = post_ok(srv, "/v1/generate", dict(base, max_tokens=room, temperature=0, ignore_eos=True))
        assert count == room and capped["ids"] == list(filled) and capped["finish"] == "length", (filled, capped)
        alone_and_together(srv, [dict(base, prompt=p, temperature=0, ignore_eos=on) for p, on in (("a", True), ("ab", False), ("ab", True), ("abc", True))])
        refuses_ignore_eos(srv)
    finally:
        srv.close()
    return k, n


# A turn in Qwen3's chat format answered without thinking, so the greedy reply is short and ends at the model's end token.
IGNORE_EOS_LINE = "Say hello in one short sentence. /no_think"
IGNORE_EOS_PROMPT = "<|im_start|>user\n" + IGNORE_EOS_LINE + "<|im_end|>\n<|im_start|>assistant\n"


def check_ignore_eos_real(model):
    """On a real model a greedy reply that ends early at the end token runs to its limit with ignore_eos, through generate and chat on the CLI and all four routes, greedy and seeded, a stop text still ending it; with and without it side by side each request gives its own ids."""
    n, prompt = 48, IGNORE_EOS_PROMPT
    greedy, seeded = ("--temp", "0"), ("--temp", "0.8", "--seed", "11")
    early, k = cli_reply(model, prompt, n, greedy)
    full, count = cli_reply(model, prompt, n, greedy + ("--ignore-eos",))
    assert k < n and count == n and full.startswith(early), (early, k, full, count)
    drawn, count = cli_reply(model, prompt, n, seeded + ("--ignore-eos",))
    assert count == n, (drawn, count)
    early, full, drawn = repaired(early), repaired(full), repaired(drawn)
    # A stop text reached only past the masked end token still ends the reply.
    stop = full[len(early):len(early) + 4]
    assert stop and stop not in early, (early, full)
    stopped = repaired(cli_reply(model, prompt, n, greedy + ("--ignore-eos", "--stop", stop))[0])
    assert full.startswith(stopped) and stop in stopped and len(stopped) < len(full), (stopped, full)
    chat_early = cli_chat_reply(model, IGNORE_EOS_LINE, n, greedy)
    chat_full = cli_chat_reply(model, IGNORE_EOS_LINE, n, greedy + ("--ignore-eos",))
    srv = Server(model)
    try:
        base = {"prompt": prompt, "max_tokens": n}
        for body, text, tokens, finish in (({"temperature": 0}, early, k, "eos"), ({"temperature": 0, "ignore_eos": True}, full, n, "length"),
                                           ({"temperature": 0.8, "seed": 11, "ignore_eos": True}, drawn, n, "length"),
                                           ({"temperature": 0, "ignore_eos": True, "stop": [stop]}, stopped, None, "stop")):
            reply = post_ok(srv, "/v1/generate", dict(base, **body))
            assert reply["text"] == text and reply["finish"] == finish and (tokens is None or reply["tokens"] == tokens), (body, reply, text)
        reply = post_ok(srv, "/v1/completions", dict(base, temperature=0, ignore_eos=True))
        assert reply["choices"][0]["text"] == full and reply["choices"][0]["finish_reason"] == "length", reply
        messages = [{"role": "system", "content": ""}, {"role": "user", "content": IGNORE_EOS_LINE}]
        for body, text, finish in (({}, chat_early, "eos"), ({"ignore_eos": True}, chat_full, "length")):
            reply = post_ok(srv, "/v1/chat", dict({"messages": messages, "max_tokens": n, "temperature": 0}, **body))
            assert reply["text"] == text and reply["finish"] == finish and (finish == "eos") == (reply["tokens"] < n), (body, reply, text)
        reply = post_ok(srv, "/v1/chat/completions", {"messages": messages, "max_tokens": n, "temperature": 0, "ignore_eos": True})
        assert reply["choices"][0]["message"] == split_reply(chat_full) and reply["choices"][0]["finish_reason"] == "length", (reply, chat_full)
        alone_and_together(srv, [dict(base, temperature=0, ignore_eos=on) for on in (False, True)] +
                           [dict(base, temperature=0.8, seed=11, ignore_eos=True), dict(base, prompt="The capital of France is", temperature=0, ignore_eos=True)])
    finally:
        srv.close()
    return k, n


def check_dtype(model):
    """Explicit CPU policies are reported by health and reach the same generation as the CLI."""
    for requested, effective, how in (("f16", "f16", "native"), ("f32", "f32", "native"),
                                     ("bf16", "bf16", "emulated"), ("auto", "f16", "native")):
        flags = ("--device", "cpu", "--threads", "1", "--dtype", requested)
        srv = Server(model, *flags)
        try:
            record = srv.get("/v1/health")["precision"]
            paths = common.CPU_DTYPE_PATHS[effective]
            assert record == {"requested": requested, "declared": "bf16", "effective": effective,
                              "devices": [{"device": "cpu", "effective": effective, "how": how, "paths": paths}]}, record
            reply = post_ok(srv, "/v1/generate", {"prompt": "abc", "max_tokens": 3, "temperature": 0})
            want, count = cli_reply(model, "abc", 3, flags + ("--temp", "0"))
            assert reply["text"] == repaired(want) and len(reply["ids"]) == count, (requested, reply, want)
        finally:
            srv.close()


def check_service(srv, requests, n):
    """The service record in /v1/health (docs/SERVER.md, The price table) after `requests` requests of `n` tokens each, then a live request's own times while it generates."""
    health = srv.get("/v1/health")
    service = health["service"]
    assert set(service) == {"stages", "rows", "requests", "objective", "reply_share"}, service
    objective = service["objective"]
    assert objective["reply_tokens_per_s"] == 8 and objective["max_step_gap_ms"] == 500 and objective["gap_ms"] >= 0, objective
    assert set(objective["since_start"]) == {"met", "unmet", "capped"} and objective["since_start"]["capped"] <= objective["since_start"]["met"] + objective["since_start"]["unmet"], objective
    share = service["reply_share"]
    assert set(share) == {"last", "since_start"} and 0 <= share["last"] <= 0.75 and share["since_start"]["bounded"] <= share["since_start"]["priced"] <= share["since_start"]["stages"], share
    assert service["stages"], service
    for stage in service["stages"]:
        since = stage["since_start"]
        assert since["passes"] > 0 and since["measured_ms"] >= 0 and since["longest_ms"] > 0, stage
        # The totals are whole milliseconds, which a tiny model's passes may not fill; the last passes' own times are finer.
        assert 0 < since["predicted"] <= since["passes"] and (since["predicted_ms"] > 0 or any(p["predicted_ms"] > 0 for p in stage["recent"])), stage
        assert since["over_prediction"] <= since["predicted"] and since["error_ms"] >= 0, stage
        assert since["recording_ms"] >= since["lookup_wait_ms"] + since["sum_wait_ms"] - 1 and since["after_recording_ms"] >= 0, stage
        assert stage["recent"] and len(stage["recent"]) <= 8, stage
        for p in stage["recent"]:
            assert p["measured_ms"] >= 0 and p["predicted_ms"] >= 0 and (p["decode_rows"] or p["chunks"]), p
        assert stage["prices"]["decode"] and stage["prices"]["chunks"], stage
        for kind in ("decode", "chunks", "rides"):
            for run in stage["prices"][kind]:
                assert len(run["rows"]) == len(run["ms"]) == len(run["last_ms"]) == len(run["samples"]) > 0, run
                assert all(k > 0 for k in run["samples"]) and all(ms >= 0 for ms in run["last_ms"]), run
                # A decode cell prices from the lesser of its second and third measures, its first paying the width's one-time costs; a slice cell from its first.
                assert all((ms > 0) == (kind != "decode" or k > 2) for ms, k in zip(run["ms"], run["samples"])), run
    rows = service["rows"]["since_start"]
    assert rows["decode"] > 0 and rows["prompt"] > 0 and sum(rows["prompt_by_band"]) >= rows["prompt"], rows
    times = service["requests"]
    for name in ("queue_wait_ms", "first_token_ms", "inter_token_ms"):
        q = times[name]
        assert set(q) == {"count", "p50", "p95", "p99", "max"} and 0 <= q["p50"] <= q["p95"] <= q["p99"] <= q["max"], (name, q)
    assert times["queue_wait_ms"]["count"] == times["first_token_ms"]["count"] >= requests and times["inter_token_ms"]["count"] > 0, times
    assert times["first_token_ms"]["max"] > 0 and times["inter_token_ms"]["max"] > 0, times
    return check_live_request_times(srv, min(400, health["server"]["request_tokens"] - 8))


def check_live_request_times(srv, max_tokens):
    # A request generating: each poll asks the next round boundary for a snapshot and gives the one before, so it is polled until its item shows tokens.
    body = {"prompt": "a", "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True}
    seen = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(post_ok, srv, "/v1/generate", body)
        for _ in range(2000):
            items = [i for i in srv.get("/v1/health")["requests"]["live"]["items"] if i["published_tokens"] > 2]
            if items:
                seen = items[0]
                break
            if request.done():
                break
            time.sleep(0.005)
        request.result()
    if seen:
        assert seen["first_token_ms"] <= seen["elapsed_ms"] and seen["queued_ms"] <= seen["first_token_ms"], seen
        assert seen["inter_token_ms"] > 0, seen
    return seen is not None


def check_server(model, prompts, n, long_n, chat, texts, prefix=None, flags=()):
    # The CLI's texts are taken before the server starts, since a tensor group is refused beside another process on its cards.
    wanted = {p: cli_greedy_text(model, p, n, flags) for p in prompts + ([prefix + " The second"] if prefix else [])}
    srv = Server(model, *flags)
    def check_idle(before):
        time.sleep(0.02)
        after = srv.get("/v1/health")["requests"]["live"]
        assert after["total"] == 0 and after["items"] == [], after
        assert after["sample_elapsed_ms"] >= before["sample_elapsed_ms"], (before, after)
        assert all(after["work"][k] >= v for k, v in before["work"].items()), (before, after)
        # A pending natural boundary may publish final work; idle polling cannot refresh an unchanged snapshot.
        if after["work"] == before["work"]:
            assert after == before, ("idle polling refreshed unchanged work", before, after)
    try:
        health = srv.get("/v1/health")
        assert health["status"] == "ok" and health["requests"]["now"]["active"] == 0, health
        dtype = health["precision"]
        assert set(dtype) == {"requested", "declared", "effective", "devices"} and dtype["requested"] == srv.requested_dtype, dtype
        assert dtype["declared"] in ("f32", "f16", "bf16") and dtype["effective"] in ("f32", "f16", "bf16", "int8"), dtype
        assert dtype["devices"], dtype
        # The groups and the units in their names (docs/design/OPERATING.md), and the route a load balancer polls without waiting on the scheduler.
        assert set(health) >= {"status", "server", "precision", "topology", "requests", "reuse", "pressure", "reread", "drafting", "passes", "service"} and "pacing" not in health and "timing" not in health, health
        topology = health["topology"]
        assert topology["mode"] in ("single", "layer", "tensor", "staged_tensor") and isinstance(topology["mixed_roles"], bool), topology
        assert isinstance(topology.get("lookups"), list), topology
        assert topology["tensor_width"] >= 1 and len(topology["devices"]) == len(dtype["devices"]), topology
        assert [d["index"] for d in topology["devices"]] == list(range(len(dtype["devices"]))), topology
        assert [d["name"] for d in topology["devices"]] == [d["device"] for d in dtype["devices"]], topology
        assert all(d["member"] == d["index"] % topology["tensor_width"] for d in topology["devices"]), topology
        assert topology["embedding_members"] and topology["head_members"], topology
        assert len(topology["layers"]) > 0 and topology["stages"], topology
        assert topology["stages"][0]["first_layer"] == 0 and topology["stages"][-1]["end_layer"] == len(topology["layers"]), topology
        assert all(a["end_layer"] == b["first_layer"] for a, b in zip(topology["stages"], topology["stages"][1:])), topology
        for layer in topology["layers"]:
            assert layer["index"] < len(topology["layers"]) and layer["mixer_members"] and layer["ffn_members"], topology
            assert all(i < len(topology["devices"]) for i in layer["mixer_members"] + layer["ffn_members"]), topology
            stream = layer["expert_stream"]
            assert stream is None or (stream["members"] and stream["min_prompt_tokens"] >= 2), topology
        for lookup in topology["lookups"]:
            assert lookup["storage"] in ("device", "file", "host") and lookup["type"], lookup
            assert lookup["layer"] < len(topology["layers"]) and lookup["rows"] > 0, lookup
            assert lookup["row_bytes"] > 0 and lookup["bytes"] == lookup["rows"] * lookup["row_bytes"], lookup
            assert lookup["members"] == topology["layers"][lookup["layer"]]["mixer_members"], lookup
            assert all(member < len(topology["devices"]) for member in lookup["members"]), lookup
        # The passes formed since start, those formed while replies and prompt work both waited by kind (docs/SERVER.md, The service rule), the scheduler's holds and waits on the stages' threads, and the pacing of chunks' stages.
        since = health["passes"]["since_start"]
        assert set(since) == {"prompt", "continued", "rule_replies", "rule_chunks", "rule_mixed", "rule_jobs", "holds", "stage_waits", "paces", "idle_paces", "queued_groups", "urgent_taken", "urgent_refused", "argmax_rows", "argmax_ids", "argmax_reads", "fed", "lookups_kept", "lookups_restarted", "lookups_late", "job_stops", "job_stop_rows", "prompt_stops", "prompt_stop_rows"}, health["passes"]
        queued = since.pop("queued_groups")
        assert set(queued) == {"mean", "max"} and isinstance(queued["max"], int) and 0 <= queued["mean"] <= queued["max"], queued
        assert all(isinstance(v, int) and v >= 0 for v in since.values()), health["passes"]
        info = health["server"]
        assert info["version"] and info["numerics"] and info["uptime_s"] >= 0 and info["context_tokens"] > 0 and info["devices"], info
        assert health["requests"]["limits"]["active"] >= 1 and health["requests"]["limits"]["queued"] >= 1, health["requests"]
        assert set(health["requests"]["since_start"]) == {"finished", "prompt_tokens", "generated_tokens", "unauthorized", "shifts", "shifted_tokens"}, health["requests"]
        live = health["requests"]["live"]
        assert set(live) == {"sample_elapsed_ms", "limit", "total", "omitted", "items", "work"}, live
        assert live["limit"] == 64 and live["total"] == live["omitted"] == 0 and live["items"] == [], live
        assert isinstance(live["sample_elapsed_ms"], int) and live["sample_elapsed_ms"] >= 0, live
        assert live["work"] == {"prefilled_tokens": 0, "generated_tokens": 0}, live
        time.sleep(0.02)
        assert srv.get("/v1/health")["requests"]["live"] == live, "idle polling refreshed the cached snapshot"
        assert health["work"] == {"since_start": {"prefilled_tokens": 0, "generated_tokens": 0}}, health
        assert set(health["reuse"]) == {"since_start", "device", "host", "disk", "boundaries", "misses", "scans", "restore", "moves"}, health["reuse"]
        assert set(health["reuse"]["scans"]) == {"since_start"} and isinstance(health["reuse"]["scans"]["since_start"], int), health["reuse"]["scans"]
        assert health["reuse"]["misses"] == {"since_start": 0, "last": None}, health["reuse"]["misses"]
        restore = health["reuse"]["restore"]["since_start"]
        assert {"reads", "promotions", "copies", "from_host", "from_disk", "timeouts", "read_ms", "hold_ms", "enqueue_ms", "copies_ms"} <= set(restore) and all(v == 0 for v in restore.values()), restore
        moves = health["reuse"]["moves"]["since_start"]
        assert {"parked", "forked", "consumed", "job_gave_way", "job_lost", "to_host", "read_done", "write_whole", "disk_removed"} <= set(moves) and all(isinstance(v, int) for v in moves.values()), moves
        assert srv.get("/v1/live") == {"status": "ok"}
        for device in dtype["devices"]:
            assert set(device) == {"device", "how", "paths", "effective"} and device["device"] and device["paths"], device
            assert device["how"] in ("native", "emulated", "fallback"), device
        models = srv.get("/v1/models")
        assert models["object"] == "list" and models["data"][0]["object"] == "model", models
        assert models["data"][0]["context_length"] == health["server"]["request_tokens"] > 0, (models, health["server"])
        # The model's name is its file name, with each byte that belongs to no UTF-8 character replaced by its own U+FFFD; every reply decodes as UTF-8 only if it is.
        # Python reads such a byte of a file name as a lone surrogate from U+DC80 to U+DCFF.
        name = "".join("\ufffd" if "\udc80" <= ch <= "\udcff" else ch for ch in os.path.basename(model))
        assert models["data"][0]["id"] == name and health["server"]["model"] == name, (models, health, name)

        # Greedy through the server gives the CLI's text, and the replies are kept for the checks that follow.
        expected, replies = {}, {}
        published = 0
        for prompt in prompts:
            status, reply = srv.post("/v1/generate", {"prompt": prompt, "max_tokens": n, "temperature": 0})
            assert status == 200, reply
            assert reply["text"] == wanted[prompt], (prompt, reply["text"], wanted[prompt])
            assert reply["finish"] in ("eos", "length", "stop"), reply
            expected[prompt] = reply["ids"]
            replies[prompt] = reply
            published += len(reply["ids"])
            finished = srv.wait(lambda h: not h["requests"]["now"]["active"] and not h["requests"]["live"]["total"],
                                "completed request remained active or cached")
            work = finished["work"]["since_start"]
            assert set(work) == {"prefilled_tokens", "generated_tokens"} and work["generated_tokens"] == published, work
            assert isinstance(work["prefilled_tokens"], int) and work["prefilled_tokens"] > 0, work
            final_live = finished["requests"]["live"]
            assert final_live["items"] == [], final_live
            check_idle(final_live)

        # The same requests four at a time give the same ids each.
        results = {}
        def worker(p):
            results[p] = srv.post("/v1/generate", {"prompt": p, "max_tokens": n, "temperature": 0})
        threads = [threading.Thread(target=worker, args=(p,)) for p in prompts[:4]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for p in prompts[:4]:
            status, reply = results[p]
            assert status == 200 and reply["ids"] == expected[p], (p, reply, expected[p])
        since = srv.wait(lambda h: h["requests"]["since_start"]["finished"] >= 4 + len(prompts), "finished requests were not counted")["requests"]["since_start"]
        assert since["prompt_tokens"] > 0 and since["generated_tokens"] > 0, since
        check_service(srv, 4 + len(prompts), n)

        # A stream: token events, then the end marker, with the same ids.
        events = srv.stream("/v1/generate", {"prompt": prompts[0], "max_tokens": n, "temperature": 0, "stream": True})
        ids = [e["id"] for e in events if e and "id" in e]
        assert ids == expected[prompts[0]], (ids, expected[prompts[0]])
        assert events[-1] is None and events[-2].get("done") is True, events[-2:]

        # A seeded sampled request is reproducible.
        a = srv.post("/v1/generate", {"prompt": prompts[0], "max_tokens": n, "temperature": 1.0, "seed": 7})[1]
        b = srv.post("/v1/generate", {"prompt": prompts[0], "max_tokens": n, "temperature": 1.0, "seed": 7})[1]
        assert a["ids"] == b["ids"], (a, b)

        # Refusals: a bad body, and a request past the context.
        assert srv.post("/v1/generate", {"prompt": ""})[0] == 400
        limit = srv.get("/v1/health")["server"]["request_tokens"]
        assert srv.post("/v1/generate", {"prompt": " the" * (limit + 1), "max_tokens": 1})[0] == 413
        # A number its field cannot hold is refused before any cast, and -1, no cap or no seed on the compatible routes, is refused on the native route as a cap or a seed.
        for field, value in (("max_tokens", 3e9), ("top_k", 1e10), ("seed", -1)):
            status, err = srv.post("/v1/generate", dict({"prompt": "a", "max_tokens": 2}, **{field: value}))
            assert status == 400 and field in err["error"], (field, status, err)
        assert srv.post("/v1/generate", {"prompt": "a", "max_tokens": -1})[0] == 400
        # A sampling field outside the range the CLI's flag takes is refused, the penalty's synonym on the compatible route too, and the ends of each range are accepted.
        # A top_k of -1 is refused here on the native route only, since the compatible routes take it as no top-k.
        for field, value in (("temperature", -0.5), ("temperature", "0.5"), ("temperature", 1e39), ("top_k", -1), ("top_p", 1.5),
                             ("top_p", -0.1), ("penalty", 0.5)):
            status, err = srv.post("/v1/generate", dict({"prompt": "a", "max_tokens": 2}, **{field: value}))
            assert status == 400 and field in err["error"], (field, value, status, err)
        for field in ("penalty", "repetition_penalty"):
            status, err = srv.post("/v1/completions", {"prompt": "a", "max_tokens": 2, field: 0.9})
            assert status == 400 and field in err["error"]["message"], (field, status, err)
        status, reply = srv.post("/v1/generate", {"prompt": "a", "max_tokens": 2, "temperature": 0, "top_k": 0, "top_p": 1, "penalty": 1})
        assert status == 200 and reply["ids"], (status, reply)
        # Stop texts are bounded, 16 of at most 256 bytes each (infer::Sampling), refused past either bound with the field and the bound named, and the bounds themselves are accepted.
        status, err = srv.post("/v1/generate", {"prompt": "a", "max_tokens": 2, "stop": ["x"] * 17})
        assert status == 400 and "stop" in err["error"] and "16" in err["error"], (status, err)
        status, err = srv.post("/v1/completions", {"prompt": "a", "max_tokens": 2, "stop": "x" * 257})
        assert status == 400 and "stop" in err["error"]["message"] and "256" in err["error"]["message"], (status, err)
        status, reply = srv.post("/v1/generate", {"prompt": "a", "max_tokens": 2, "stop": ["x" * 256] * 16})
        assert status == 200 and reply["ids"], (status, reply)

        check_tokenize(srv, model, texts, replies, models["data"][0]["vocab"], chat)

        # A client that leaves mid-stream once its reply has begun, and the server ends with nothing active.
        # The reply's head goes out once the request is queued and `live` is the previous round's view, so the wait needs nothing queued or paused as well.
        common.leave_mid_stream(srv.port, {"prompt": prompts[0], "max_tokens": long_n, "temperature": 0}, 64)
        cleared = srv.wait(lambda h: all(h["requests"]["now"][k] == 0 for k in ("active", "queued", "paused")) and h["requests"]["live"]["total"] == 0,
                           "a cancelled request stayed active or cached", 60)["requests"]["live"]
        check_idle(cleared)

        # /v1/chat renders through the template and answers; the synthetic model's 16-token context has no room for a rendered turn.
        if chat:
            status, reply = srv.post("/v1/chat", {"messages": [{"role": "user", "content": prompts[0]}],
                                                  "max_tokens": 2, "temperature": 0})
            assert status == 200 and reply["tokens"] >= 1, reply

        # The compatible routes: /v1/completions gives the native route's greedy text in the standard shape, whole and streamed, and /v1/chat/completions renders the same template as /v1/chat (docs/TESTS.md).
        # An absent max_tokens, or -1, means no cap, checked on the synthetic model only, since the real model's uncapped reply would run long.
        if not chat:
            limit = models["data"][0]["context_length"]
            uncapped = []
            for cap in ({}, {"max_tokens": -1}):
                status, reply = srv.post("/v1/completions", dict({"prompt": prompts[0], "temperature": 0}, **cap))
                assert status == 200 and reply["choices"][0]["finish_reason"] in ("stop", "length"), reply
                assert reply["usage"]["completion_tokens"] >= 1 and reply["usage"]["total_tokens"] <= limit, reply
                uncapped.append((reply["choices"][0]["text"], reply["usage"]["completion_tokens"]))
            assert uncapped[0] == uncapped[1], uncapped
        status, reply = srv.post("/v1/completions", {"prompt": prompts[0], "max_tokens": n, "temperature": 0})
        assert status == 200 and reply["object"] == "text_completion", reply
        assert reply["choices"][0]["text"] == wanted[prompts[0]], reply
        assert reply["choices"][0]["finish_reason"] in ("stop", "length"), reply
        assert reply["usage"]["total_tokens"] == reply["usage"]["prompt_tokens"] + reply["usage"]["completion_tokens"], reply
        # The timings a client shows speed from: prompt tokens prefilled and reused, and generation after the first token.
        t = reply["timings"]
        assert t["prompt_n"] + t["cache_n"] == reply["usage"]["prompt_tokens"], reply
        assert t["predicted_n"] == max(reply["usage"]["completion_tokens"] - 1, 0) and t["prompt_ms"] >= 0, reply
        # Without drafts every token is a step's, a step drawing the end of text included, and the request line gives the same passes.
        ended = reply["choices"][0]["finish_reason"] == "stop"
        assert t["steps"] - reply["usage"]["completion_tokens"] in ((0, 1) if ended else (0,)) and t["verifies"] == t["drafted"] == t["kept"] == 0, t
        assert 0 <= t["pass_ms"] <= t["predicted_ms"], t
        assert last_request_passes(srv)[:4] == [t["steps"], 0, 0, 0], t
        events = srv.stream("/v1/completions", {"prompt": prompts[0], "max_tokens": n, "temperature": 0, "stream": True,
                                                "stream_options": {"include_usage": True}})
        assert events[-1] is None and events[-2]["usage"]["completion_tokens"] == len(expected[prompts[0]]), events[-3:]
        assert events[-3]["choices"][0]["finish_reason"] in ("stop", "length") and "timings" in events[-3], events[-3]
        assert "".join(e["choices"][0]["text"] for e in events[:-2]) == reply["choices"][0]["text"], events
        status, err = srv.post("/v1/completions", {"prompt": prompts[0], "n": 2})
        assert status == 400 and err["error"]["message"], err
        # Clients send a seed of -1 for a random one, and the compatible routes sample it as they sample a request with no seed; a seed below -1 is still refused.
        sampled = [srv.post("/v1/completions", dict({"prompt": prompts[0], "max_tokens": n, "temperature": 1.0}, **seed))
                   for seed in ({}, {"seed": -1})]
        assert all(status == 200 for status, _ in sampled), sampled
        assert sampled[0][1]["choices"][0]["text"] == sampled[1][1]["choices"][0]["text"], sampled
        status, err = srv.post("/v1/completions", {"prompt": prompts[0], "max_tokens": 2, "seed": -2})
        assert status == 400 and "seed" in err["error"]["message"], err
        # Clients send a top_k of -1 for no top-k, and the compatible routes sample it as top_k 0, which keeps every token; a top_k below -1 is still refused.
        sampled = [srv.post("/v1/completions", {"prompt": prompts[0], "max_tokens": n, "temperature": 1.0, "seed": 7, "top_k": k})
                   for k in (0, -1)]
        assert all(status == 200 for status, _ in sampled), sampled
        assert sampled[0][1]["choices"][0]["text"] == sampled[1][1]["choices"][0]["text"], sampled
        status, err = srv.post("/v1/completions", {"prompt": prompts[0], "max_tokens": 2, "top_k": -2})
        assert status == 400 and "top_k" in err["error"]["message"], err
        check_logprobs(srv, prompts, n, chat)
        # A body past the size limit is refused while it is read, still in the compatible route's error shape.
        head, err = srv.oversized("/v1/chat/completions")
        assert head.startswith(b"HTTP/1.1 413") and isinstance(err["error"], dict) and err["error"]["message"], (head, err)
        if chat:
            status, reply = srv.post("/v1/chat/completions",
                                     {"messages": [{"role": "user", "content": [{"type": "text", "text": prompts[0]}]}],
                                      "max_completion_tokens": 2, "temperature": 0})
            assert status == 200 and reply["object"] == "chat.completion", reply
            assert reply["choices"][0]["message"]["role"] == "assistant" and reply["usage"]["completion_tokens"] >= 1, reply
            events = srv.stream("/v1/chat/completions", {"messages": [{"role": "user", "content": prompts[0]}],
                                                         "max_tokens": 2, "temperature": 0, "stream": True})
            assert events[0]["choices"][0]["delta"]["role"] == "assistant", events[0]
            assert events[-1] is None and events[-2]["choices"][0]["finish_reason"] in ("stop", "length"), events[-2:]

        # Prefix reuse: a long prompt, then the same prompt with a different ending; the second forks the first's full blocks, prefills only what follows, and its greedy text equals the CLI's for the whole.
        if prefix:
            first = prefix + " The first"
            second = prefix + " The second"
            status, a = srv.post("/v1/generate", {"prompt": first, "max_tokens": n, "temperature": 0})
            assert status == 200 and a["reused_tokens"] == 0, a
            status, b = srv.post("/v1/generate", {"prompt": second, "max_tokens": n, "temperature": 0})
            assert status == 200 and b["reused_tokens"] > 0, b
            assert b["text"] == wanted[second], (b["text"],)
            health = srv.get("/v1/health")
            assert health["reuse"]["since_start"]["forks"] >= 1 and health["reuse"]["device"]["now"]["entries"] >= 1, health
            # The pool's fill: nothing runs, so the running requests hold none of it, and the kept conversations hold some and no more than there is.
            assert health["requests"]["now"]["kv_tokens"] == 0 and 0 < health["reuse"]["device"]["now"]["kv_tokens"] <= health["server"]["kv_tokens"], health
        return len(prompts)
    finally:
        srv.close()


# A model whose next token follows from its last alone, since its one layer adds nothing to the embedding: after a line feed it writes "qr</think>o", then its end of text.
# Its template writes a turn's reasoning in angle brackets apart from its reply, and the reply three times over, so a render tells a turn split into "o" and "qr" from one left whole or split the other way.
REASONING_CONFIG = {"block_count": 1, "embedding_length": 16, "feed_forward_length": 8, "attention.head_count": 2,
                    "attention.head_count_kv": 1, "attention.key_length": 8, "context_length": 512}
REASONING_REPLY = b"qr</think>o"
REASONING_TEMPLATE = ("{% if messages[-1]['role'] != 'user' %}{{ raise_exception('The last message must be the user\\'s.') }}{% endif %}"
                      "{{ messages|length }}{% for m in messages %}|{{ m.role }}:"
                      "{% if m.reasoning_content is defined %}<{{ m.reasoning_content }}>{% endif %}{{ m.content * 3 }}{% endfor %}"
                      "{% if add_generation_prompt %}|assistant:\n{% endif %}")
# The same without the reasoning, as a template that knows none is written.
PLAIN_TEMPLATE = ("{{ messages|length }}{% for m in messages %}|{{ m.role }}:{{ m.content * 3 }}{% endfor %}"
                  "{% if add_generation_prompt %}|assistant:\n{% endif %}")
# The same opening the reply inside <think>, as the Qwen 3.5 templates do, so the reply's reasoning is "qr" and its content "o", unless the request sets enable_thinking false, which closes the <think> in the prompt as those templates do.
OPEN_TEMPLATE = PLAIN_TEMPLATE.replace("|assistant:\n", "|assistant:{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n"
                                                        "{% else %}<think>\n{% endif %}")


def split_reply(text, opened=False):
    """The message the compatible chat route gives for reply `text`, written from the rule rather than the server's code: a reply inside <think>, opened by the template (`opened`) or by the reply after any newlines, gives the text up to the first </think> as reasoning_content, without the newlines around it, and the rest as content, without the newlines opening it; a cut-off reply is all reasoning; any other reply is all content."""
    if not opened:
        body = text.lstrip("\n")
        if not body.startswith("<think>"):
            return {"role": "assistant", "content": text}
        text = body[len("<think>"):]
    reasoning, closed, rest = text.partition("</think>")
    return {"role": "assistant", "reasoning_content": reasoning.strip("\n"), "content": rest.lstrip("\n") if closed else ""}


def chain_tensors(chain, vocab, cfg):
    """The weights of a model of one layer that adds nothing to the embedding, whose next token follows from its last alone: each token of `chain` is one dimension of the embedding, and the head maps that dimension to the token after it."""
    width, ff, hd = cfg["embedding_length"], cfg["feed_forward_length"], cfg["attention.key_length"]
    q, kv = cfg["attention.head_count"] * hd, cfg["attention.head_count_kv"] * hd
    assert len(set(chain)) == len(chain) and len(chain) - 1 <= width
    embedding, head = [0.0] * (width * vocab), [0.0] * (width * vocab)
    for dim, (token, following) in enumerate(zip(chain, chain[1:])):
        embedding[token * width + dim] = 1.0
        head[following * width + dim] = 1.0
    tensors = [("token_embd.weight", [width, vocab], embedding), ("output.weight", [width, vocab], head)]
    tensors += [(name, [size], [1.0] * size) for name, size in (("output_norm.weight", width), ("blk.0.attn_norm.weight", width),
                                                                ("blk.0.ffn_norm.weight", width), ("blk.0.attn_q_norm.weight", hd),
                                                                ("blk.0.attn_k_norm.weight", hd))]
    tensors += [(name, shape, [0.0] * (shape[0] * shape[1]))
                for name, shape in (("blk.0.attn_q.weight", [width, q]), ("blk.0.attn_k.weight", [width, kv]),
                                    ("blk.0.attn_v.weight", [width, kv]), ("blk.0.attn_output.weight", [q, width]),
                                    ("blk.0.ffn_gate.weight", [width, ff]), ("blk.0.ffn_up.weight", [width, ff]),
                                    ("blk.0.ffn_down.weight", [ff, width]))]
    return [(name, None, shape, values) for name, shape, values in tensors]


def reasoning_tensors():
    """The weights of that model: its chain runs from the line feed through the reply's bytes to the end of text."""
    return chain_tensors([ord("\n")] + list(REASONING_REPLY) + [f32.VOCAB - 1], f32.VOCAB, REASONING_CONFIG)


# A weather tool as a client declares it, its days an integer.
WEATHER_TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city.",
                                                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                                                                  "required": ["city"]}}}]
# DeepSeek-V4.1's DSML marker, before each spaced tag name of its calls block.
DSML = "\uff5cDSML\uff5c"
# Replies of calls to it in the formats the pinned templates write, each cut into pieces that become tokens of their own, so a stream's chunks split tags and arguments.
# The JSON reply opens with the empty reasoning the Qwen3 template writes back for a last turn; the function reply follows the <think> the Qwen 3.8 template opens, and the DSML reply the one the 1214 template opens.
TOOL_REPLIES = {
    "Qwen3 (official repositories)": ["<think>\n\n</think>\n\n<tool", "_call>\n{\"na", "me\": \"get_", "weather\", \"argu", "ments\": {\"ci", "ty\": \"Par",
                                      "is\", \"days\": 3}", "}\n</tool_", "call>"],
    "Qwen3.8": ["\n</think>\n\n<tool_ca", "ll>\n<function=get_w", "eather>\n<para", "meter=city>\nPa", "ris\n</parameter>\n<parameter=da",
                "ys>\n3\n</param", "eter>\n</function>\n</tool", "_call>"],
    "Inkling-2-Mini (unsloth GGUF)": ["<|message_model|><|content_thinking|>Ch", "eck.<|end_mes", "sage|><|message_model|>get_", "weather<|content_invoke_",
                                      "tool_json|>{\"name\": \"get_weather\", \"ar", "gs\": {\"ci", "ty\": \"Par", "is\", \"days\": 3}", "}<|end_mes", "sage|>"],
    "DeepSeek-V4.1-Flash-1214": ["Check.</th", "ink>\n\n<" + DSML + " cal", "ls>\n<" + DSML + " invoke name=\"get_", "weather\">\n<" + DSML + " parameter name=\"ci",
                                 "ty\" string=\"true\">Par", "is</" + DSML + " parameter>\n<" + DSML + " parameter name=\"days\" string=\"fal", "se\">3</" + DSML + " param",
                                 "eter>\n</" + DSML + " invoke>\n</" + DSML, " calls>"],
    "Mistral 5 Nano (ggml-org GGUF)": ["[THINK]", "Ch", "eck.", "[/THINK]", "[TOOL_CALLS]", "get_", "weather", "[ARGS]", "{\"ci", "ty\": \"Par", "is\", \"days\": 3", "}"],
}
# The last byte of the prompt each reply follows: the line feed ending the generation prompt, or the user message's own end under Inkling-2-Mini and Mistral 5, which have none.
PROMPT_ENDS = {"Inkling-2-Mini (unsloth GGUF)": ">", "DeepSeek-V4.1-Flash-1214": ">", "Mistral 5 Nano (ggml-org GGUF)": "]"}
WEATHER_ARGUMENTS = "{\"city\": \"Paris\", \"days\": 3}"
# A reply of two calls under the Qwen3 template, the token that closes the first also opening the second.
TWO_CALLS = ["<think>\n\n</think>\n\n<tool_call>\n{\"name\": \"get_", "weather\", \"arguments\": {\"city\": \"Par", "is\"}}\n</tool_",
             "call>\n<tool_call>\n{\"name\": \"get_weather\", \"argu", "ments\": {\"city\": \"Tok", "yo\"}}\n</tool_call>"]
# A reply of two DSML calls in one block under the 1214 template, the token that closes the first also opening the second.
DSML_TWO = ["Check.</think>\n\n<" + DSML + " calls>\n<" + DSML + " invoke name=\"get_weather\">\n<" + DSML + " parameter name=\"city\" string=\"true\">Par",
            "is</" + DSML + " parameter>\n</" + DSML + " invoke>\n<" + DSML + " invoke name=\"get_", "weather\">\n<" + DSML + " parameter name=\"city\" string=\"true\">Tok",
            "yo</" + DSML + " parameter>\n</" + DSML + " invoke>\n</" + DSML + " calls>"]
# Two calls under Mistral 5's template, their tags tokens of their own, and a reply that only spells reasoning and a call, in tokens that are no tag.
BRACKET_TWO = ["[THINK]", "Check [TOOL_CALLS].", "[/THINK]", "Two:\n", "[TOOL_CALLS]", "get_weather", "[ARGS]", "{\"city\": \"Par", "is\"}",
               "[TOOL_CALLS]", "get_", "weather", "[ARGS]", "{\"city\": \"}[TOOL_CALLS]x[ARGS]", "\"}"]
BRACKET_SPELLED = ["[THI", "NK]no[/THINK] [TOOL_", "CALLS]get_weather[ARGS]", "{\"city\": \"Paris\"}"]
# A function call under the Qwen 3.8 template whose one parameter is a list of objects, as a task checklist tool takes it.
TASK_VALUE = "[{\"content\": \"Plan\", \"status\": \"pending\"}, {\"content\": \"Build\"}]"
TASK_REPLY = ["\n</think>\n\n<tool_call>\n<function=create_tasks>\n<parameter=tasks>\n", TASK_VALUE[:20], TASK_VALUE[20:], "\n</parameter>\n</function>\n</tool_call>"]
TASK_ARGUMENTS = "{\"tasks\": " + TASK_VALUE + "}"


def task_tool(schema, defs=None):
    """The checklist tool with `schema` as its one parameter's, and `defs` as its parameters' $defs."""
    parameters = {"type": "object", "properties": {"tasks": schema}, "required": ["tasks"]}
    if defs:
        parameters["$defs"] = defs
    return {"type": "function", "function": {"name": "create_tasks", "description": "A task checklist.", "parameters": parameters}}


TASK_ITEM = {"type": "object", "properties": {"id": {"type": "string"}, "content": {"type": "string"},
                                              "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "cancelled"]}},
             "required": ["content"]}
# The ways a request may declare that list, or leave the tool out.
TASK_TOOLS = [("an array", [task_tool({"type": "array", "items": TASK_ITEM})]),
              ("an array or null", [task_tool({"anyOf": [{"type": "array", "items": TASK_ITEM}, {"type": "null"}]})]),
              ("a reference", [task_tool({"$ref": "#/$defs/Tasks"}, {"Tasks": {"type": "array", "items": {"$ref": "#/$defs/TaskItem"}}, "TaskItem": TASK_ITEM})]),
              ("items without a type", [task_tool({"items": TASK_ITEM})]),
              ("no type", [task_tool({"description": "The tasks."})]),
              ("a tool left out", [{"type": "function", "function": {"name": "search_tools", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}])]


def check_tool_calls(directory):
    """Tool calls on the chat routes (docs/SERVER.md, Tool calls), on a model whose reply under a pinned template is a call to a weather tool in that template's format, cut into tokens that split its tags.
    /v1/chat/completions gives the call in the compatible shape, whole and streamed, with finish_reason tool_calls and a null content; /v1/chat gives the text whole; tool_choice "none" is the request without tools.
    The loop's second request, the call sent back as the reply gave it with the tool's result, reuses the first request's history past its reply, which the server read again as the client sends it back.
    The tools of the chat fixture render through /v1/tokenize as the reference renders them under every pinned template, are refused under a template that writes no tool-call format, and what the server cannot honour is refused with its reason.
    parallel_tool_calls false ends a reply of two calls at the first call's close, the compatible reply holding one call and /v1/chat's text ending with the token that closes it.
    Under DeepSeek-V4.1-Flash-1214's template, two DSML calls in one block are two calls whole and streamed, their results render alike in either order, and parallel_tool_calls false keeps the first.
    Under Mistral 5's template, whose tags are tokens, two calls after reasoning and text are read whole and streamed, one with parallel_tool_calls false ends at its last brace, and a reply that only spells the tags is all content.
    A function call's list of objects is that list, whole and streamed, under a schema declaring it an array, through anyOf, through $ref, by its items, with no type and for a tool the request leaves out, and a string under one declaring a string."""
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_chat_template.json"), encoding="utf-8") as f:
        fixture = json.load(f)
    templates = {t["name"]: t for t in fixture["templates"]}
    model = os.path.join(directory, "tools.gguf")
    config = dict(REASONING_CONFIG, context_length=4096)
    byte = build_byte_vocab()
    # Long enough under every template that the reply's next turn passes the extent from which a device reads it again (Scheduler::follow).
    ask = [{"role": "user", "content": "Weather in Paris?" + " It is for a walk along the river." * 10}]
    rendered = 0
    for name, pieces in TOOL_REPLIES.items():
        vocab = byte + ["".join(byte[b] for b in p.encode()) for p in pieces] + ["<|endoftext|>"]
        eos = len(vocab) - 1
        f32.write_model(model, chain_tensors([ord(PROMPT_ENDS.get(name, "\n"))] + list(range(256, eos)) + [eos], len(vocab), config), templates[name]["template"], eos,
                        config=config, tokens=vocab)
        reply = "".join(pieces)
        srv = Server(model)
        try:
            body = {"messages": ask, "tools": WEATHER_TOOLS, "temperature": 0, "max_tokens": 64}
            status, got = srv.post("/v1/chat/completions", body)
            choice = got["choices"][0]
            [call] = choice["message"]["tool_calls"]
            assert status == 200 and choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None, (name, got)
            assert call["id"].startswith("call_") and call["type"] == "function" and call["function"] == {"name": "get_weather", "arguments": WEATHER_ARGUMENTS}, (name, call)
            first = got["usage"]["prompt_tokens"]
            events = srv.stream("/v1/chat/completions", dict(body, stream=True))
            deltas = [e["choices"][0]["delta"] for e in events if e and e.get("choices")]
            pieces_seen = [t for d in deltas for t in d.get("tool_calls", [])]
            assert deltas[0]["role"] == "assistant" and pieces_seen[0]["id"].startswith("call_") and pieces_seen[0]["id"] != call["id"] and pieces_seen[0]["function"]["name"] == "get_weather", (name, deltas)
            assert len(pieces_seen) > 2 and all(t["index"] == 0 for t in pieces_seen) and "".join(t["function"]["arguments"] for t in pieces_seen) == WEATHER_ARGUMENTS, (name, pieces_seen)
            assert "".join(d.get("content", "") for d in deltas) == "" and events[-2]["choices"][0]["finish_reason"] == "tool_calls", (name, events[-2])
            status, native = srv.post("/v1/chat", body)
            assert status == 200 and native["text"] == reply and "tool_calls" not in native, (name, native)
            # tool_choice "none" is the request without tools: the same prompt and the reply as text.
            status, plain = srv.post("/v1/chat/completions", {"messages": ask, "temperature": 0, "max_tokens": 64})
            status_none, none = srv.post("/v1/chat/completions", dict(body, tool_choice="none"))
            assert status == status_none == 200 and none["usage"]["prompt_tokens"] == plain["usage"]["prompt_tokens"] < first, (name, none, plain)
            assert none["choices"][0]["message"] == plain["choices"][0]["message"] and "tool_calls" not in none["choices"][0]["message"], (name, none)
            assert none["choices"][0]["finish_reason"] == "stop", none
            if name == "Inkling-2-Mini (unsloth GGUF)":
                literal = {"role": "assistant", "content": plain["choices"][0]["message"]["content"]}
                tail = {"role": "user", "content": "Again?"}
                def tokens(back):
                    status, got = srv.post("/v1/tokenize", {"messages": ask + [back, tail]})
                    assert status == 200, got
                    return got["tokens"]
                assert tokens(literal) == tokens(dict(literal, reasoning_content="")), "disabled tool text lost from assistant history"
                assert tokens(literal) != tokens(dict(literal, content="")), "literal reply rendered as empty"
                raw = {"role": "assistant", "content": native["text"]}
                status, follow = srv.post("/v1/chat", dict(body, messages=ask + [raw, tail], max_tokens=1))
                status_ref, explicit = srv.post("/v1/chat", dict(body, messages=ask + [choice["message"], tail], max_tokens=1))
                assert status == status_ref == 200 and follow["prompt_tokens"] == explicit["prompt_tokens"], (follow, explicit)
            # The loop's second request reuses the first's history past its reply.
            srv.wait(lambda h: h["reread"]["since_start"]["jobs"] >= 1, "the reply of calls was not read again", 60)
            # The client sends the reply back as it gave it, its reasoning in reasoning_content where there is some, so the kept conversation is reused (docs/SPECULATIVE.md, section 2, Idle re-prefill).
            back = {"role": "assistant", "content": None, "tool_calls": [call]}
            if choice["message"].get("reasoning_content"):
                back["reasoning_content"] = choice["message"]["reasoning_content"]
            result = {"role": "tool", "tool_call_id": call["id"], "content": "21"}
            status, again = srv.post("/v1/chat/completions", dict(body, messages=ask + [back, result]))
            assert status == 200 and again["timings"]["cache_n"] > first, (name, first, again["timings"], again["usage"])
            if "reasoning_content" in back:
                # Without the reasoning the turn renders otherwise from the reasoning on: it is read again and less of the cache holds, with no error.
                bare = {k: v for k, v in back.items() if k != "reasoning_content"}
                status, less = srv.post("/v1/chat/completions", dict(body, messages=ask + [bare, result]))
                assert status == 200 and less["timings"]["cache_n"] < again["timings"]["cache_n"], (name, again["timings"], less["timings"])
            for refused, text in (({"tool_choice": "required"}, "tool_choice \"required\" is not supported"),
                                  ({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}, "tool_choice naming a function is not supported"),
                                  ({"tool_choice": "maybe"}, "tool_choice must be \"auto\" or \"none\""),
                                  ({"parallel_tool_calls": "yes"}, "parallel_tool_calls must be true or false"),
                                  ({"tools": {"type": "function"}}, "tools must be an array"),
                                  ({"tools": [{"function": {"name": "f"}}]}, "tools[0] must be"),
                                  ({"tools": [{"type": "function", "function": {"name": "f", "strict": True}}]}, "tools[0].function.strict is not supported")):
                for path in ("/v1/chat/completions", "/v1/chat"):
                    status, err = srv.post(path, dict(body, **refused))
                    message = err["error"]["message"] if isinstance(err.get("error"), dict) else err.get("error", "")
                    assert status == 400 and text in message, (path, refused, status, err)
            status, err = srv.post("/v1/completions", {"prompt": "x", "tools": WEATHER_TOOLS})
            assert status == 400 and "the completions route renders no chat template" in err["error"]["message"], err
            # The fixture's conversations with tools, through /v1/tokenize, as the reference renders them under every pinned template.
        finally:
            srv.close()
    for t in fixture["templates"]:
        f32.write_model(model, reasoning_tensors(), t["template"], f32.VOCAB - 1, config=config, tokens=byte + [fixture["eos_token"]])
        srv = Server(model)
        try:
            for case in t["cases"]:
                if not case.get("tools") or any("tool_calls" in m for m in case["messages"]) or not case["generate"]:
                    continue
                body = {"messages": case["messages"], "tools": case["tools"]}
                if "vars" in case:
                    body["chat_template_kwargs"] = case["vars"]
                status, got = srv.post("/v1/tokenize", body)
                if "expected" not in case:
                    assert status == 400, (t["name"], case["name"], got)
                    continue
                status, text = srv.post("/v1/detokenize", {"tokens": got["tokens"]})
                assert status == 200 and text["text"] == case["expected"], (t["name"], case["name"], text)
                rendered += 1
        finally:
            srv.close()
    f32.write_model(model, reasoning_tensors(), PLAIN_TEMPLATE, f32.VOCAB - 1, config=config, tokens=byte + [fixture["eos_token"]])
    srv = Server(model)
    try:
        status, got = srv.post("/v1/tokenize", {"messages": ask, "tools": WEATHER_TOOLS})
        assert status == 400 and got["error"].startswith("tools are not supported by this model's chat template"), (status, got)
    finally:
        srv.close()
    # Tags that are tokens, under Mistral 5's template: two calls, one with parallel_tool_calls false, and tags only spelled.
    for reply in (BRACKET_TWO, BRACKET_SPELLED):
        vocab = byte + ["".join(byte[b] for b in p.encode()) for p in reply] + ["<|endoftext|>"]
        eos = len(vocab) - 1
        f32.write_model(model, chain_tensors([ord("]")] + list(range(256, eos)) + [eos], len(vocab), config), templates["Mistral 5 Nano (ggml-org GGUF)"]["template"], eos,
                        config=config, tokens=vocab)
        srv = Server(model)
        try:
            body = {"messages": ask, "tools": WEATHER_TOOLS, "temperature": 0, "max_tokens": 64}
            for parallel in (True, False):
                asked = dict(body, parallel_tool_calls=parallel)
                status, got = srv.post("/v1/chat/completions", asked)
                assert status == 200, got
                message, finish = got["choices"][0]["message"], got["choices"][0]["finish_reason"]
                events = srv.stream("/v1/chat/completions", dict(asked, stream=True))
                deltas = [e["choices"][0]["delta"] for e in events if e and e.get("choices")]
                joined = {key: "".join(d.get(key) or "" for d in deltas) for key in ("content", "reasoning_content")}
                streamed = {}
                for t in (t for d in deltas for t in d.get("tool_calls", [])):
                    call = streamed.setdefault(t["index"], {"name": "", "arguments": ""})
                    for key in call:
                        call[key] += t["function"].get(key) or ""
                status, native = srv.post("/v1/chat", asked)
                assert status == 200 and events[-2]["choices"][0]["finish_reason"] == finish, (native, events[-2])
                if reply is BRACKET_SPELLED:
                    assert message == {"role": "assistant", "content": "".join(reply)} and finish == "stop" and not streamed, (message, finish, streamed)
                    assert joined == {"content": "".join(reply), "reasoning_content": ""} and native["text"] == "".join(reply), (joined, native)
                    continue
                want = [{"name": "get_weather", "arguments": a} for a in ("{\"city\": \"Paris\"}", "{\"city\": \"}[TOOL_CALLS]x[ARGS]\"}")][:2 if parallel else 1]
                assert [c["function"] for c in message["tool_calls"]] == want == [streamed[k] for k in sorted(streamed)] and finish == "tool_calls", (message, streamed, finish)
                assert (message["content"], message["reasoning_content"]) == ("Two:\n", "Check [TOOL_CALLS].") == (joined["content"], joined["reasoning_content"]), (message, joined)
                kept = reply if parallel else reply[:9]
                assert native["text"] == "".join(kept) and native["tokens"] == got["usage"]["completion_tokens"] == len(kept), (native, got["usage"])
            # A stop text cuts the reply where it stands, and with thinking and tools left out of a stop no mark of a tag reaches the client.
            status, got = srv.post("/v1/chat/completions", dict(body, stop=["[ARGS]"]))
            assert status == 200 and got["choices"][0]["message"].get("tool_calls") is None and got["choices"][0]["message"]["content"].isascii(), got
        finally:
            srv.close()
    # parallel_tool_calls false ends a reply of two calls at the first call's close: one call whole and streamed, the text on /v1/chat ending with the token that closes it.
    vocab = byte + ["".join(byte[b] for b in p.encode()) for p in TWO_CALLS] + ["<|endoftext|>"]
    eos = len(vocab) - 1
    f32.write_model(model, chain_tensors([ord("\n")] + list(range(256, eos)) + [eos], len(vocab), config), templates["Qwen3 (official repositories)"]["template"], eos,
                    config=config, tokens=vocab)
    srv = Server(model)
    try:
        body = {"messages": ask, "tools": WEATHER_TOOLS, "temperature": 0, "max_tokens": 64}
        status, both = srv.post("/v1/chat/completions", body)
        assert status == 200 and [json.loads(c["function"]["arguments"])["city"] for c in both["choices"][0]["message"]["tool_calls"]] == ["Paris", "Tokyo"], both
        for parallel in (False, True):
            status, got = srv.post("/v1/chat/completions", dict(body, parallel_tool_calls=parallel))
            calls = got["choices"][0]["message"]["tool_calls"] if status == 200 else None
            assert status == 200 and got["choices"][0]["finish_reason"] == "tool_calls" and len(calls) == (1 if not parallel else 2), (parallel, status, got)
            assert calls[0]["function"]["arguments"] == "{\"city\": \"Paris\"}" and got["choices"][0]["message"]["content"] is None, (parallel, got)
        assert got["usage"]["completion_tokens"] == len(TWO_CALLS), got
        status, one = srv.post("/v1/chat/completions", dict(body, parallel_tool_calls=False))
        assert one["usage"]["completion_tokens"] == 4, one
        events = srv.stream("/v1/chat/completions", dict(body, parallel_tool_calls=False, stream=True))
        pieces = [t for e in events if e and e.get("choices") for t in e["choices"][0]["delta"].get("tool_calls", [])]
        assert {t["index"] for t in pieces} == {0} and "".join(t["function"]["arguments"] for t in pieces) == "{\"city\": \"Paris\"}", pieces
        assert events[-2]["choices"][0]["finish_reason"] == "tool_calls" and events[-1] is None, events[-2:]
        status, native = srv.post("/v1/chat", dict(body, parallel_tool_calls=False))
        assert status == 200 and native["text"] == "".join(TWO_CALLS[:4]) and native["tokens"] == 4, native
    finally:
        srv.close()
    # Two DSML calls in one block under the 1214 template: both whole and streamed, each with its index, sent back with their results in either order, and one with parallel_tool_calls false.
    vocab = byte + ["".join(byte[b] for b in p.encode()) for p in DSML_TWO] + ["<|endoftext|>"]
    eos = len(vocab) - 1
    f32.write_model(model, chain_tensors([ord(">")] + list(range(256, eos)) + [eos], len(vocab), config), templates["DeepSeek-V4.1-Flash-1214"]["template"], eos,
                    config=config, tokens=vocab)
    srv = Server(model)
    try:
        body = {"messages": ask, "tools": WEATHER_TOOLS, "temperature": 0, "max_tokens": 64}
        status, both = srv.post("/v1/chat/completions", body)
        message = both["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        assert status == 200 and both["choices"][0]["finish_reason"] == "tool_calls" and message["content"] is None and message["reasoning_content"] == "Check.", both
        assert [c["function"] for c in calls] == [{"name": "get_weather", "arguments": "{\"city\": \"%s\"}" % city} for city in ("Paris", "Tokyo")], calls
        assert len({c["id"] for c in calls}) == 2, calls
        events = srv.stream("/v1/chat/completions", dict(body, stream=True))
        pieces = [t for e in events if e and e.get("choices") for t in e["choices"][0]["delta"].get("tool_calls", [])]
        assert [t["index"] for t in pieces] == sorted(t["index"] for t in pieces) and {t["index"] for t in pieces} == {0, 1}, pieces
        for index, city in enumerate(("Paris", "Tokyo")):
            mine = [t for t in pieces if t["index"] == index]
            assert mine[0]["id"].startswith("call_") and mine[0]["function"]["name"] == "get_weather" and all("id" not in t for t in mine[1:]), mine
            assert "".join(t["function"]["arguments"] for t in mine) == "{\"city\": \"%s\"}" % city, mine
        assert events[-2]["choices"][0]["finish_reason"] == "tool_calls", events[-2]
        # The template orders tool results by their calls, so results sent in either order render alike, and the second request reuses the first's history.
        back = {"role": "assistant", "content": None, "reasoning_content": "Check.", "tool_calls": calls}
        results = [{"role": "tool", "tool_call_id": c["id"], "content": str(21 + k)} for k, c in enumerate(calls)]
        ids = []
        for order in (results, results[::-1]):
            status, got = srv.post("/v1/tokenize", dict(body, messages=ask + [back] + order))
            assert status == 200, got
            ids.append(got["tokens"])
        assert ids[0] == ids[1], "tool results render by their calls' order"
        srv.wait(lambda h: h["reread"]["since_start"]["jobs"] >= 1, "the reply of calls was not read again", 60)
        status, again = srv.post("/v1/chat/completions", dict(body, messages=ask + [back] + results))
        assert status == 200 and again["timings"]["cache_n"] > both["usage"]["prompt_tokens"], (both["usage"], again["timings"])
        status, one = srv.post("/v1/chat/completions", dict(body, parallel_tool_calls=False))
        assert status == 200 and [c["function"]["arguments"] for c in one["choices"][0]["message"]["tool_calls"]] == ["{\"city\": \"Paris\"}"], one
        assert one["choices"][0]["finish_reason"] == "tool_calls" and one["usage"]["completion_tokens"] == 2, one
        status, native = srv.post("/v1/chat", dict(body, parallel_tool_calls=False))
        assert status == 200 and native["text"] == "".join(DSML_TWO[:2]) and native["tokens"] == 2, native
    finally:
        srv.close()
    # A function call's array value is the array however the request's schema declares it, and where the request leaves the tool out, as a client that gives large tools' schemas on request does.
    vocab = byte + ["".join(byte[b] for b in p.encode()) for p in TASK_REPLY] + ["<|endoftext|>"]
    eos = len(vocab) - 1
    f32.write_model(model, chain_tensors([ord("\n")] + list(range(256, eos)) + [eos], len(vocab), config), templates["Qwen3.8"]["template"], eos,
                    config=config, tokens=vocab)
    srv = Server(model)
    try:
        for what, tools in TASK_TOOLS:
            body = {"messages": ask, "tools": tools, "temperature": 0, "max_tokens": 64}
            status, got = srv.post("/v1/chat/completions", body)
            calls = got["choices"][0]["message"].get("tool_calls") if status == 200 else None
            assert status == 200 and calls and calls[0]["function"] == {"name": "create_tasks", "arguments": TASK_ARGUMENTS}, (what, status, got)
            events = srv.stream("/v1/chat/completions", dict(body, stream=True))
            pieces = [t for e in events if e and e.get("choices") for t in e["choices"][0]["delta"].get("tool_calls", [])]
            assert "".join(t["function"]["arguments"] for t in pieces) == TASK_ARGUMENTS, (what, pieces)
        # A parameter the schema declares a string keeps the same text as a string.
        status, got = srv.post("/v1/chat/completions", {"messages": ask, "temperature": 0, "max_tokens": 64, "tools": [task_tool({"type": "string"})]})
        assert status == 200 and got["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == json.dumps({"tasks": TASK_VALUE}), got
    finally:
        srv.close()
    # A template that writes no tool-call format refuses tools.
    f32.write_model(model, reasoning_tensors(), PLAIN_TEMPLATE, f32.VOCAB - 1, config=config)
    srv = Server(model)
    try:
        status, err = srv.post("/v1/chat/completions", {"messages": ask, "tools": WEATHER_TOOLS})
        assert status == 400 and "writes no tool-call format the server reads" in err["error"]["message"], err
        status, got = srv.post("/v1/chat/completions", {"messages": ask, "tools": WEATHER_TOOLS, "tool_choice": "none", "max_tokens": 4})
        assert status == 200, got
    finally:
        srv.close()
    return rendered


def reasoning_render(messages):
    """What the template renders for `messages`, written out here, with the assistant's header after them."""
    text = "%d" % len(messages)
    for m in messages:
        text += "|%s:%s%s" % (m["role"], "<%s>" % m["reasoning_content"] if "reasoning_content" in m else "", m["content"] * 3)
    return text + "|assistant:\n"


def check_reasoning(model):
    """chat records its reply as a turn split at </think>, and the server reads an assistant message a client sends back the same way, whether its reasoning stays in the content, comes as reasoning_content or is null: all render the second turn alike.
    With a template that names no reasoning_content, both keep the turn whole instead.
    Under the Qwen 3.8 template of the chat fixture, which shows earlier reasoning only from reasoning_content, chat's two turns are the reference's renders with the reply split, the second beginning with the first, and the server's second turn is the same.
    The render shows in the prompt's token count, a token a byte in this vocabulary: chat's for each turn, which starts no prefix of the last so each is read whole, and the server's for the same conversation, which /v1/tokenize counts alike."""
    f32.write_model(model, reasoning_tensors(), REASONING_TEMPLATE, f32.VOCAB - 1, config=REASONING_CONFIG)
    reply = REASONING_REPLY.decode()
    first = [{"role": "system", "content": ""}, {"role": "user", "content": "a"}]
    second = first + [{"role": "assistant", "content": "o", "reasoning_content": "qr"}, {"role": "user", "content": "b"}]
    p = common.run_process(["chat", model, "--system", "", "--temp", "0", "-n", "16", "--verbose"], input=b"a\nb\n", timeout=60)
    assert p.returncode == 0, p.stderr
    assert common.cli_stdout(p.stdout).endswith(b"\n" + REASONING_REPLY + b"\n" + REASONING_REPLY + b"\n"), p.stdout
    counts = [int(x) for x in re.findall(rb"Processing (\d+) prompt tokens", p.stderr)]
    assert counts == [len(reasoning_render(first)), len(reasoning_render(second))], (counts, reasoning_render(second))
    srv = Server(model)
    try:
        status, got = srv.post("/v1/chat", {"messages": first, "max_tokens": 16, "temperature": 0})
        assert status == 200 and got["text"] == reply and got["prompt_tokens"] == counts[0], got
        raw = first + [{"role": "assistant", "content": reply}, {"role": "user", "content": "b"}]
        null = first + [{"role": "assistant", "content": reply, "reasoning_content": None}, {"role": "user", "content": "b"}]
        for messages in (raw, null):
            status, got = srv.post("/v1/chat", {"messages": messages, "max_tokens": 16, "temperature": 0})
            assert status == 200 and got["text"] == reply and got["prompt_tokens"] == counts[1], (messages, got)
        status, got = srv.post("/v1/chat/completions", {"messages": second, "max_tokens": 16, "temperature": 0})
        assert status == 200 and got["choices"][0]["message"]["content"] == reply and "reasoning_content" not in got["choices"][0]["message"], got
        assert got["usage"]["prompt_tokens"] == counts[1], got
        # /v1/tokenize renders messages as the chat routes do, so it counts the same prompt for each form of the turn.
        for messages in (raw, null, second):
            status, got = srv.post("/v1/tokenize", {"messages": messages})
            assert status == 200 and got["count"] == counts[1], (messages, got)
        # A reasoning_content that is not a string is refused, and so is a conversation the template raises on, with its message, by the chat routes and by /v1/tokenize.
        bad = first + [{"role": "assistant", "content": "o", "reasoning_content": 5}, {"role": "user", "content": "b"}]
        for path in ("/v1/chat", "/v1/tokenize"):
            status, err = srv.post(path, {"messages": bad, "max_tokens": 4})
            assert status == 400 and "reasoning_content" in err["error"], (path, err)
        raised = first + [{"role": "assistant", "content": "o"}]
        status, err = srv.post("/v1/chat/completions", {"messages": raised, "max_tokens": 4})
        assert status == 400 and err["error"]["message"].endswith("The last message must be the user's."), err
        status, err = srv.post("/v1/tokenize", {"messages": raised})
        assert status == 400 and err["error"].endswith("The last message must be the user's."), err
    finally:
        srv.close()
    f32.write_model(model, reasoning_tensors(), PLAIN_TEMPLATE, f32.VOCAB - 1, config=REASONING_CONFIG)
    whole = first + [{"role": "assistant", "content": reply}, {"role": "user", "content": "b"}]
    p = common.run_process(["chat", model, "--system", "", "--temp", "0", "-n", "16", "--verbose"], input=b"a\nb\n", timeout=60)
    assert p.returncode == 0, p.stderr
    counts = [int(x) for x in re.findall(rb"Processing (\d+) prompt tokens", p.stderr)]
    assert counts == [len(reasoning_render(first)), len(reasoning_render(whole))], (counts, reasoning_render(whole))
    srv = Server(model)
    try:
        status, got = srv.post("/v1/chat", {"messages": whole, "max_tokens": 16, "temperature": 0})
        assert status == 200 and got["text"] == reply and got["prompt_tokens"] == counts[1], got
    finally:
        srv.close()
    # A template that opens the reply inside <think>: the compatible chat route gives the text before </think> as reasoning_content and the rest as content, whole and streamed, while the native route keeps the text whole.
    f32.write_model(model, reasoning_tensors(), OPEN_TEMPLATE, f32.VOCAB - 1, config=REASONING_CONFIG)
    srv = Server(model)
    try:
        body = {"messages": first, "max_tokens": 16, "temperature": 0}
        status, got = srv.post("/v1/chat/completions", body)
        message = got["choices"][0]["message"]
        assert status == 200 and message == split_reply(reply, opened=True) == {"role": "assistant", "reasoning_content": "qr", "content": "o"}, got
        events = srv.stream("/v1/chat/completions", dict(body, stream=True))
        deltas = [e["choices"][0]["delta"] for e in events if e and e.get("choices")]
        assert deltas[0]["role"] == "assistant" and events[-1] is None, events
        assert "".join(d.get("reasoning_content", "") for d in deltas) == "qr" and "".join(d.get("content", "") for d in deltas) == "o", deltas
        status, got = srv.post("/v1/chat", body)
        assert status == 200 and got["text"] == reply, got
        # chat_template_kwargs reach the template: with enable_thinking false the prompt closes the <think>, so the whole reply is content; the native chat route and /v1/tokenize render the same prompt.
        off = dict(body, chat_template_kwargs={"enable_thinking": False})
        status, got = srv.post("/v1/chat/completions", off)
        assert status == 200 and got["choices"][0]["message"] == split_reply(reply) == {"role": "assistant", "content": reply}, got
        closed = len(reasoning_render(first).replace("|assistant:\n", "|assistant:<think>\n\n</think>\n\n"))
        assert got["usage"]["prompt_tokens"] == closed, (got, closed)
        status, got = srv.post("/v1/tokenize", {"messages": first, "chat_template_kwargs": {"enable_thinking": False}})
        assert status == 200 and got["count"] == closed, got
        for bad, text in (({"chat_template_kwargs": [1]}, "chat_template_kwargs must be an object"),
                          ({"chat_template_kwargs": {"messages": []}}, "chat_template_kwargs cannot set messages"),
                          ({"chat_template_kwargs": {"x": {"y": 1}}}, "chat_template_kwargs values must be")):
            status, err = srv.post("/v1/chat/completions", dict(body, **bad))
            assert status == 400 and text in err["error"]["message"], (bad, err)
    finally:
        srv.close()
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_chat_template.json"), encoding="utf-8") as f:
        fixture = json.load(f)
    [qwen38] = [t for t in fixture["templates"] if t["name"] == "Qwen3.8"]
    assert qwen38["split_turns"] and fixture["turn_before"] == first and fixture["turn_after"] == second[-1:]
    expected = [qwen38["first"]["expected"], qwen38["turns"][fixture["turn_texts"].index(reply)]["expected"]]
    assert expected[1].startswith(expected[0]), expected
    f32.write_model(model, reasoning_tensors(), qwen38["template"], f32.VOCAB - 1, config=REASONING_CONFIG)
    p = common.run_process(["chat", model, "--system", "", "--temp", "0", "-n", "16", "--verbose"], input=b"a\nb\n", timeout=60)
    assert p.returncode == 0, p.stderr
    assert common.cli_stdout(p.stdout).endswith(b"\n" + REASONING_REPLY + b"\n" + REASONING_REPLY + b"\n"), p.stdout
    counts = [int(x) for x in re.findall(rb"Processing (\d+) prompt tokens", p.stderr)]
    assert counts == [len(x.encode()) for x in expected], (counts, expected)
    srv = Server(model)
    try:
        for messages in (whole, second):
            status, got = srv.post("/v1/chat", {"messages": messages, "max_tokens": 16, "temperature": 0})
            assert status == 200 and got["text"] == reply and got["prompt_tokens"] == counts[1], (messages, got)
            status, got = srv.post("/v1/tokenize", {"messages": messages})
            assert status == 200 and got["count"] == counts[1], (messages, got)
    finally:
        srv.close()


# The fields the compatible routes cannot honour, each with a value that asks for something, and the fields they ignore because their default is harmless.
# The chat route takes tool_choice "auto" (docs/SERVER.md, Tool calls), which the completions route, without tools, refuses.
REFUSED_FIELDS = [("tools", [{"type": "function", "function": {"name": "f"}}]), ("tool_choice", "auto"), ("tool_choice", {"type": "function"}),
                  ("response_format", {"type": "json_object"}), ("logit_bias", {"5": 10}), ("best_of", 2), ("echo", True), ("suffix", "x"),
                  ("reasoning_effort", "low"), ("n", 2)]
IGNORED_FIELDS = {"user": "u", "metadata": {"k": "v"}, "store": False, "service_tier": "auto", "parallel_tool_calls": True,
                  "stream_options": {"include_usage": False}, "model": "anything", "tools": [], "tool_choice": "none",
                  "response_format": {"type": "text"}, "logit_bias": {}, "best_of": 1, "echo": False, "suffix": None, "reasoning_effort": None}


def check_api_fields(model, directory):
    """The compatible routes refuse a field they cannot honour with a 400 that names it, and ignore the ones whose default is harmless.
    presence_penalty, frequency_penalty and min_p are read by every route and by generate and chat, refused outside their ranges, and at their neutral values change nothing.
    An assistant message with null content and tool_calls renders as an empty content, and the role developer as system.
    A stop text is left out of the compatible routes' reply, whole and streamed, and stays in /v1/generate's; usage carries the cached tokens."""
    prompt, n = "ab", 12
    srv = Server(model)
    try:
        base = {"prompt": prompt, "max_tokens": n, "temperature": 0}
        plain = srv.raw("/v1/generate", base)
        for name, value in (("presence_penalty", 0), ("frequency_penalty", 0), ("min_p", 0), ("presence_penalty", 0.0)):
            assert srv.raw("/v1/generate", dict(base, **{name: value})) == plain, name
        for name, bad in (("presence_penalty", [2.5, -2.5, "x"]), ("frequency_penalty", [2.5, -2.5, "x"]), ("min_p", [1.5, -0.1, "x"])):
            for path in ("/v1/generate", "/v1/completions"):
                for value in bad:
                    status, err = srv.post(path, dict(base, **{name: value}))
                    assert status == 400, (path, name, value, status, err)
                    message = err["error"]["message"] if isinstance(err["error"], dict) else err["error"]
                    assert name in message, (path, name, value, err)
        # min_p 1 keeps only the likeliest token, so a drawn reply at any temperature is the greedy one.
        greedy = post_ok(srv, "/v1/generate", base)["ids"]
        drawn = post_ok(srv, "/v1/generate", dict(base, temperature=1.5, seed=7))["ids"]
        assert post_ok(srv, "/v1/generate", dict(base, temperature=1.5, seed=7, min_p=1))["ids"] == greedy
        # The greedy reply repeats tokens, so a penalty for repeating them changes it, each by its own rule.
        for name in ("presence_penalty", "frequency_penalty"):
            assert post_ok(srv, "/v1/generate", dict(base, **{name: 2}))["ids"] != greedy, name
        assert drawn != greedy, (drawn, greedy)
        assert post_ok(srv, "/v1/completions", dict(base, temperature=1.5, seed=7, min_p=1))["choices"][0]["text"] == post_ok(srv, "/v1/completions", base)["choices"][0]["text"]
        # The same through the CLI, where the flags are the same three names, refused outside the same ranges.
        want, count = cli_reply(model, prompt, n, ("--temp", "0"))
        assert cli_reply(model, prompt, n, ("--temp", "1.5", "--seed", "7", "--min-p", "1")) == (want, count)
        assert cli_reply(model, prompt, n, ("--temp", "0", "--presence-penalty", "0", "--frequency-penalty", "0", "--min-p", "0")) == (want, count)
        for flag, bad in (("--presence-penalty", "2.5"), ("--frequency-penalty", "-2.5"), ("--min-p", "1.5")):
            p = common.run_process(["generate", model, prompt, "-n", "2", flag, bad], cache="f32")
            assert p.returncode == 2 and flag.encode() in p.stderr, (flag, p.stderr)
        # Refused fields, named in the message, on both compatible routes; ignored ones change nothing.
        for path, body in (("/v1/completions", base), ("/v1/chat/completions", {"messages": [{"role": "user", "content": "a"}], "max_tokens": 2})):
            for name, value in REFUSED_FIELDS:
                if path == "/v1/chat/completions" and (name, value) == ("tool_choice", "auto"):
                    continue
                status, err = srv.post(path, dict(body, **{name: value}))
                assert status == 400 and name in err["error"]["message"], (path, name, value, status, err)
        answer = post_ok(srv, "/v1/completions", base)["choices"][0]["text"]
        for name, value in IGNORED_FIELDS.items():
            status, reply = srv.post("/v1/completions", dict(base, **{name: value}))
            assert status == 200 and reply["choices"][0]["text"] == answer, (name, value, reply)
        status, err = srv.post("/v1/completions", dict(base, prompt=["a", "b"]))
        assert status == 400 and "prompt" in err["error"]["message"] and "one" in err["error"]["message"], err
        status, reply = srv.post("/v1/completions", dict(base, prompt=["ab"]))
        assert status == 200, reply
        assert reply["usage"]["prompt_tokens_details"] == {"cached_tokens": reply["timings"]["cache_n"]}, reply
        events = srv.stream("/v1/completions", dict(base, stream=True, stream_options={"include_usage": True}))
        assert "prompt_tokens_details" in events[-2]["usage"], events[-2]
    finally:
        srv.close()

    fields = os.path.join(directory, "fields.gguf")
    f32.write_model(fields, reasoning_tensors(), OPEN_TEMPLATE, f32.VOCAB - 1, config=REASONING_CONFIG)
    srv = Server(fields)
    try:
        first = [{"role": "system", "content": ""}, {"role": "user", "content": "a"}]
        call = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
        chat = {"max_tokens": 16, "temperature": 0}
        # Null content beside tool_calls renders as an empty content; without tool_calls it is still refused.
        with_calls = first + [{"role": "assistant", "content": None, "tool_calls": call}, {"role": "user", "content": "b"}]
        empty = first + [{"role": "assistant", "content": ""}, {"role": "user", "content": "b"}]
        counts = []
        for messages in (with_calls, empty, first + [{"role": "assistant", "tool_calls": call}, {"role": "user", "content": "b"}]):
            status, got = srv.post("/v1/tokenize", {"messages": messages})
            assert status == 200, (messages, got)
            counts.append(got["count"])
        assert counts[0] == counts[1] == counts[2], counts
        status, got = srv.post("/v1/chat/completions", dict(chat, messages=with_calls))
        assert status == 200 and got["usage"]["prompt_tokens"] == counts[0], got
        status, err = srv.post("/v1/chat/completions", dict(chat, messages=first + [{"role": "assistant", "content": None}, {"role": "user", "content": "b"}]))
        assert status == 400 and "content" in err["error"]["message"], err
        # The role developer is the system message.
        status, system = srv.post("/v1/tokenize", {"messages": first})
        status, got = srv.post("/v1/tokenize", {"messages": [{"role": "developer", "content": ""}, first[1]]})
        assert status == 200 and got == system, (got, system)
        # The stop text: the reply is "qr</think>o", then the end token.
        reply = REASONING_REPLY.decode()
        for stop, want_reasoning, want_content in (("</th", "qr", ""), (["</think>o", "zz"], "qr", ""), ("think>", "qr</", ""), ("o!", "qr", "o"), ("zz", "qr", "o")):
            body = dict(chat, messages=first, stop=stop)
            status, got = srv.post("/v1/chat/completions", body)
            message = got["choices"][0]["message"]
            assert status == 200 and message.get("reasoning_content", "") == want_reasoning and message["content"] == want_content, (stop, got)
            assert got["choices"][0]["finish_reason"] == "stop", got
            events = srv.stream("/v1/chat/completions", dict(body, stream=True))
            deltas = [e["choices"][0]["delta"] for e in events if e and e.get("choices")]
            assert "".join(d.get("reasoning_content", "") for d in deltas) == want_reasoning, (stop, deltas)
            assert "".join(d.get("content", "") for d in deltas) == want_content, (stop, deltas)
        prompt = "\n"
        for stop, want in (("</th", "qr"), ("r<", "q"), ("o!", reply), ("</think>o", "qr"), ("zz", reply)):
            body = {"prompt": prompt, "max_tokens": 16, "temperature": 0, "stop": stop}
            status, got = srv.post("/v1/completions", body)
            assert status == 200 and got["choices"][0]["text"] == want, (stop, got)
            events = srv.stream("/v1/completions", dict(body, stream=True))
            assert "".join(e["choices"][0]["text"] for e in events if e and e.get("choices")) == want, (stop, events)
        # The native route keeps the stop text in the reply.
        status, got = srv.post("/v1/generate", {"prompt": prompt, "max_tokens": 16, "temperature": 0, "stop": "</th"})
        assert status == 200 and got["text"] == "qr</th" and got["finish"] == "stop", got
        # A prompt long enough to fill a block is reused by its repeat, and the usage says how much.
        long = {"prompt": "\n" * 300, "max_tokens": 2, "temperature": 0}
        status, a = srv.post("/v1/completions", long)
        status, b = srv.post("/v1/completions", long)
        assert status == 200 and a["usage"]["prompt_tokens_details"]["cached_tokens"] == a["timings"]["cache_n"], a
        assert b["usage"]["prompt_tokens_details"]["cached_tokens"] == b["timings"]["cache_n"] > 0, b
    finally:
        srv.close()


def check_reply_end(directory):
    """A reply its token limit cuts inside a character, after text that could still begin a stop text, reaches a compatible client in the order it was written, whole and streamed.
    A client that stops at "###" and whose limit falls inside an emoji after "#" meets it."""
    reply = "Done #\U0001F642"
    model = os.path.join(directory, "reply-end.gguf")
    chain = [ord("\n")] + list(reply.encode()) + [f32.VOCAB - 1]
    f32.write_model(model, chain_tensors(chain, f32.VOCAB, REASONING_CONFIG), PLAIN_TEMPLATE, f32.VOCAB - 1, config=REASONING_CONFIG)
    srv = Server(model)
    try:
        wrong = []
        # 7 tokens end on the emoji's first byte, which completes no character and reads as U+FFFD; 6 end on the held "#", and 16 run to the end of text.
        for limit, want in ((7, "Done #\ufffd"), (6, "Done #"), (16, reply)):
            for path, prompt in (("/v1/completions", {"prompt": "\n"}), ("/v1/chat/completions", {"messages": [{"role": "user", "content": "a"}]})):
                body = dict(prompt, max_tokens=limit, temperature=0, stop="###")
                choice = post_ok(srv, path, body)["choices"][0]
                whole = choice["message"]["content"] if "message" in choice else choice["text"]
                assert choice["finish_reason"] == ("stop" if limit == 16 else "length"), (path, limit, choice)
                choices = [e["choices"][0] for e in srv.stream(path, dict(body, stream=True)) if e and e.get("choices")]
                streamed = "".join(c["delta"].get("content") or "" if "delta" in c else c["text"] for c in choices)
                wrong += [(path, limit, how, got, want) for how, got in (("whole", whole), ("streamed", streamed)) if got != want]
        assert not wrong, ascii(wrong)
    finally:
        srv.close()


def check_tool_messages(model):
    """A conversation as an OpenAI client sends it after tool calls, its calls' arguments as JSON text, content null beside them and tool results naming their call, renders under each pinned template as transformers renders it as the server hands it on (the chat fixture's server cases, docs/SERVER.md, Protocol): /v1/tokenize gives the ids of the reference's text, or the 400 with the template's own message where the reference raises.
    The chat routes answer such a conversation, malformed calls and a null content without calls are refused with 400, and a chat_template_kwargs value written 1.0 reaches the template as the float transformers passes."""
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_chat_template.json"), encoding="utf-8") as f:
        fixture = json.load(f)
    reply = REASONING_REPLY.decode()
    # A context the longest conversation of the fixture fits in, one byte a token.
    config = dict(REASONING_CONFIG, context_length=2048)
    # The model's end of text is the fixture's eos_token, which a template that writes eos_token renders.
    vocab = f32.build_byte_vocab() + [fixture["eos_token"]]
    checked = 0
    for t in fixture["templates"]:
        f32.write_model(model, reasoning_tensors(), t["template"], f32.VOCAB - 1, config=config, tokens=vocab)
        srv = Server(model)
        try:
            for case in t["server_cases"]:
                assert case["generate"], case["name"]
                where = (t["name"], case["name"])
                status, got = srv.post("/v1/tokenize", {"messages": case["messages"]})
                if "expected" not in case:
                    assert status == 400 and got["error"].startswith("the chat template refused the messages: "), (where, status, got)
                    if case["error_type"] in ("TemplateError", "TypeError"):
                        assert got["error"].endswith(case["error"]), (where, got, case["error"])
                    continue
                assert status == 200, (where, got)
                status, text = srv.post("/v1/detokenize", {"tokens": got["tokens"]})
                assert status == 200 and text["text"] == case["expected"], (where, text, case["expected"])
                checked += 1
            if t["name"] == "Qwen3.8":
                [calls] = [c for c in t["server_cases"] if c["name"] == "client-calls"]
                for path in ("/v1/chat", "/v1/chat/completions"):
                    status, got = srv.post(path, {"messages": calls["messages"], "max_tokens": 16, "temperature": 0})
                    assert status == 200, (path, got)
                    prompt = got["prompt_tokens"] if path == "/v1/chat" else got["usage"]["prompt_tokens"]
                    assert prompt == len(calls["expected"].encode()), (path, got)
                call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                for message, text in (({"role": "assistant", "content": None}, "message content must be a string or an array of content parts"),
                                      ({"role": "user", "content": "x", "tool_calls": [call]}, "only an assistant message may carry tool_calls"),
                                      ({"role": "assistant", "content": None, "tool_calls": {}}, "tool_calls must be an array of"),
                                      ({"role": "assistant", "content": None, "tool_calls": [dict(call, type="other")]}, "tool_calls must be an array of"),
                                      ({"role": "assistant", "content": None, "tool_calls": [dict(call, function={"name": "f", "arguments": 1})]}, "tool_calls must be an array of"),
                                      ({"role": "assistant", "content": None, "tool_calls": [dict(call, function={"name": "", "arguments": "{}"})]}, "tool_calls must be an array of"),
                                      ({"role": "tool", "content": "x", "tool_call_id": 1}, "tool_call_id must be a string"),
                                      ({"role": "user", "content": "x", "name": ["a"]}, "name must be a string")):
                    status, err = srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}, message, {"role": "user", "content": "x"}]})
                    assert status == 400 and text in err["error"]["message"], (message, status, err)
                # A top-level reasoning_effort renders as the same value in chat_template_kwargs does, and a value the template refuses comes back with its own message.
                ask = {"messages": [{"role": "user", "content": "q"}]}
                status, plain = srv.post("/v1/tokenize", ask)
                assert status == 200, plain
                status, low = srv.post("/v1/tokenize", dict(ask, reasoning_effort="low"))
                status2, kw = srv.post("/v1/tokenize", dict(ask, chat_template_kwargs={"reasoning_effort": "low"}))
                assert status == 200 and status2 == 200 and low == kw and low["count"] != plain["count"], (low, kw, plain)
                status, err = srv.post("/v1/tokenize", dict(ask, reasoning_effort="high"))
                assert status == 400 and "Unexpected reasoning effort high" in err["error"], (status, err)
        finally:
            srv.close()
    # A template variable written 1.0 is the float transformers passes, 2 the int, and a whole number of 2^53 or more, which a double may not hold, is refused.
    f32.write_model(model, reasoning_tensors(), "{{ x }}|{{ y }}|{% for m in messages %}{{ m.content }}{% endfor %}{{ '\\n' }}", f32.VOCAB - 1, config=config)
    srv = Server(model)
    try:
        status, got = srv.post("/v1/chat", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "temperature": 0,
                                            "chat_template_kwargs": {"x": 1.0, "y": 2}})
        assert status == 200 and got["text"] == reply and got["prompt_tokens"] == len("1.0|2|hi\n"), got
        status, err = srv.post("/v1/chat", {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"x": 9007199254740993}})
        assert status == 400 and "chat_template_kwargs: a whole number of 2^53 or more" in err["error"], (status, err)
        # A template that reads no reasoning_effort refuses one on every chat route rather than ignoring it, while chat_template_kwargs may still set the variable.
        hi = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "temperature": 0, "chat_template_kwargs": {"x": 1, "y": 2}}
        for path in ("/v1/chat", "/v1/chat/completions", "/v1/tokenize"):
            status, err = srv.post(path, dict(hi, reasoning_effort="low"))
            message = err["error"]["message"] if path == "/v1/chat/completions" else err["error"]
            assert status == 400 and "the model's chat template has no reasoning effort" in message, (path, status, err)
        status, got = srv.post("/v1/tokenize", dict(hi, chat_template_kwargs={"x": 1, "y": 2, "reasoning_effort": "low"}))
        assert status == 200 and got["count"] == len("1|2|hi\n"), got
    finally:
        srv.close()
    # A template that reads reasoning_effort takes the top-level field as the variable on every chat route, counted alike by /v1/tokenize; the same value in chat_template_kwargs is taken, another or a value that is not a string refused.
    f32.write_model(model, reasoning_tensors(), "{{ reasoning_effort|default('none') }}|{% for m in messages %}{{ m.content }}{% endfor %}{{ '\\n' }}", f32.VOCAB - 1, config=config)
    srv = Server(model)
    try:
        hi = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "temperature": 0}
        status, got = srv.post("/v1/tokenize", hi)
        assert status == 200 and got["count"] == len("none|hi\n"), got
        for effort in ("low", "medium", "xhigh"):
            want = len(effort + "|hi\n")
            for extra in ({"reasoning_effort": effort}, {"chat_template_kwargs": {"reasoning_effort": effort}},
                          {"reasoning_effort": effort, "chat_template_kwargs": {"reasoning_effort": effort}}):
                status, got = srv.post("/v1/tokenize", dict(hi, **extra))
                assert status == 200 and got["count"] == want, (extra, got)
            status, got = srv.post("/v1/chat", dict(hi, reasoning_effort=effort))
            assert status == 200 and got["text"] == reply and got["prompt_tokens"] == want, got
            status, got = srv.post("/v1/chat/completions", dict(hi, reasoning_effort=effort))
            assert status == 200 and got["usage"]["prompt_tokens"] == want, got
        status, got = srv.post("/v1/chat/completions", dict(hi, reasoning_effort=None))
        assert status == 200 and got["usage"]["prompt_tokens"] == len("none|hi\n"), got
        for path in ("/v1/chat", "/v1/chat/completions", "/v1/tokenize"):
            for extra, text in (({"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "medium"}}, "reasoning_effort and chat_template_kwargs.reasoning_effort differ"),
                                ({"reasoning_effort": 1}, "reasoning_effort must be a string")):
                status, err = srv.post(path, dict(hi, **extra))
                message = err["error"]["message"] if path == "/v1/chat/completions" else err["error"]
                assert status == 400 and text in message, (path, extra, status, err)
        status, err = srv.post("/v1/completions", {"prompt": "hi", "max_tokens": 4, "reasoning_effort": "low"})
        assert status == 400 and "reasoning_effort" in err["error"]["message"], (status, err)
    finally:
        srv.close()
    return checked


# The tokens each position of a logprobs request lists beside its sampled one.
TOP = 5


def check_ctx_past_context(model):
    """A request limit past the model's context (--ctx-size 1024 on a context of 512) is refused at start, once the file is read, with both numbers and the pool's flag, and the server never listens."""
    f32.write_model(model, reasoning_tensors(), PLAIN_TEMPLATE, f32.VOCAB - 1, config=REASONING_CONFIG)
    got = subprocess.run([common.exe_path()] + common.device_args(["serve", model, "--no-auth", "--port", "0", "--ctx-size", "1024"] + common.pool_args(model), "f32"), capture_output=True, timeout=300)
    err = got.stderr.decode("utf-8", "replace")
    assert got.returncode == 1 and "--ctx-size 1024 is past the model's context of 512 tokens" in err and "--kv-tokens" in err and "serving" not in err, (got.returncode, err)


def check_context_overflow(model):
    """A prompt that does not fit what a request may hold (docs/SERVER.md, A prompt larger than the context), on the synthetic chat model under a template without end tokens and a request limit of 128 tokens (--ctx-size, then a pool of 128, --kv-tokens), so a cut drops in steps of 64.
    By default a prompt that leaves a token of room is served and its reply ends at the limit, whatever cap it names, and every route refuses one that leaves none with a 413 that gives the prompt's tokens, the limit and the flag; with --context-overflow shift a conversation that grows past the pool keeps answering, each cut dropping whole messages after the system message so that the kept window starts at a user message, at the same place while the conversation grows within a step, the reply and its prompt those of a client that sent the kept messages itself; and a text prompt keeps its first rows and loses whole steps after them, saying the cut was not at a turn's end."""
    f32.write_model(model, reasoning_tensors(), PLAIN_TEMPLATE, f32.VOCAB - 1, config=REASONING_CONFIG)
    system = {"role": "system", "content": "s"}
    reply = REASONING_REPLY.decode()

    def conversation(turns):
        messages = [system]
        for t in range(turns):
            if t:
                messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": "abcd"})
        return messages

    text = "".join(chr(97 + i % 26) for i in range(150))
    # A request's limit of 128 (--ctx-size) beside a pool of at least the model's context of 512 (the context on the CPU, what a device holds there): requests are held to the limit, which /v1/health gives beside the pool.
    srv = Server(model, "--ctx-size", "128", automatic=True)
    try:
        info = srv.get("/v1/health")["server"]
        assert info["request_tokens"] == 128 and info["kv_tokens"] >= 512 and info["context_tokens"] == 512, info
        assert srv.get("/v1/models")["data"][0]["context_length"] == 128, srv.get("/v1/models")
        for path, body in (("/v1/generate", {"prompt": text, "max_tokens": 4}), ("/v1/completions", {"prompt": text, "max_tokens": 4}),
                           ("/v1/chat", {"messages": conversation(3), "max_tokens": 16}), ("/v1/chat/completions", {"messages": conversation(3), "max_tokens": 16})):
            status, err = srv.post(path, body)
            message = err["error"]["message"] if isinstance(err.get("error"), dict) else err.get("error", "")
            count = 150 if "prompt" in body else len(reasoning_render(conversation(3)))
            assert status == 413 and "%d tokens" % count in message and "128" in message and "--context-overflow shift" in message and "max_tokens" not in message, (path, status, err)
    finally:
        srv.close()
    # Under shift a reply without a cap is given room for an eighth of what a request may hold, 16 of 128: a chat of 119 rows fits and leaves 9, fewer than the reply's 12 tokens.
    # Its first turn ends a step of 64 rows past the system message, so a cut keeps the system message and the last user message.
    def near_edge(rows):
        messages = [system, {"role": "user", "content": "abcde"}, {"role": "assistant", "content": reply}, {"role": "user", "content": "e"}]
        pad = rows - len(reasoning_render(messages))
        assert pad >= 0 and pad % 3 == 0, pad
        messages[-1]["content"] += "e" * (pad // 3)
        assert len(reasoning_render(messages)) == rows
        return messages

    edge = near_edge(119)
    srv = Server(model, "--kv-tokens", "128")
    try:
        # A pool below the model's context bounds a request too, and /v1/models gives that bound, which clients size a conversation by.
        info = srv.get("/v1/health")["server"]
        listed = srv.get("/v1/models")["data"][0]["context_length"]
        assert listed == info["request_tokens"] == 128 and info["context_tokens"] == 512, (listed, info)
        # Without the flag it is served, and its reply ends at the limit with length, whether it names no cap, -1 or one past the 9 tokens left; a cap within them holds.
        for cap, made in ({}, 9), ({"max_tokens": -1}, 9), ({"max_completion_tokens": 4000}, 9), ({"max_tokens": 10}, 9), ({"max_tokens": 9}, 9), ({"max_tokens": 8}, 8):
            status, got = srv.post("/v1/chat/completions", dict({"messages": edge, "temperature": 0}, **cap))
            assert status == 200 and got["choices"][0]["finish_reason"] == "length" and got["usage"]["prompt_tokens"] == 119 and got["usage"]["completion_tokens"] == made, (cap, status, got)
            assert got["context"] == {"tokens": 119 + made, "limit": 128}, (cap, got["context"])
        status, got = srv.post("/v1/chat", {"messages": edge, "temperature": 0})
        assert status == 200 and got["prompt_tokens"] == 119 and got["tokens"] == 9 and got["context"] == {"tokens": 128, "limit": 128}, (status, got)
        events = srv.stream("/v1/chat/completions", {"messages": edge, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}})
        assert events[-1] is None and events[-2]["context"] == {"tokens": 128, "limit": 128} and events[-2]["usage"]["completion_tokens"] == 9, events
        assert [e["choices"][0]["finish_reason"] for e in events if e and e.get("choices")][-1] == "length", events
        # A prompt of 127 rows leaves one token, and one of 128 is refused on every route with its numbers and the flag, never with advice to cap it.
        for path, body in (("/v1/generate", {}), ("/v1/generate", {"max_tokens": 10 ** 9}), ("/v1/completions", {}), ("/v1/completions", {"max_tokens": 1})):
            status, got = srv.post(path, dict({"prompt": text[:127], "temperature": 0, "ignore_eos": True}, **body))
            assert status == 200 and got["context"] == {"tokens": 128, "limit": 128}, (path, body, status, got)
            assert path == "/v1/generate" or got["choices"][0]["finish_reason"] == "length", (path, body, got)
            status, err = srv.post(path, dict({"prompt": text[:128]}, **body))
            message = err["error"]["message"] if isinstance(err.get("error"), dict) else err.get("error", "")
            assert status == 413 and "128 tokens and leaves no room" in message and "--context-overflow shift" in message and "max_tokens" not in message, (path, body, status, err)
        # The native routes keep their refusal of a cap below 1.
        for cap in (0, -1):
            assert srv.post("/v1/generate", {"prompt": "a", "max_tokens": cap})[0] == 400, cap
        health = srv.get("/v1/health")["requests"]
        assert health["now"]["active"] == 0 and health["since_start"]["shifts"] == 0, health
        status, got = srv.post("/v1/chat/completions", {"messages": near_edge(110), "temperature": 0})
        assert status == 200 and got["choices"][0]["finish_reason"] == "stop" and "dropped_tokens" not in got["context"], (status, got)
    finally:
        srv.close()
    srv = Server(model, "--kv-tokens", "128", "--context-overflow", "shift")
    try:
        # With the flag it is cut now, at a message, and the reply runs whole, past the 9 rows that were left; health counts the shift, and a stream reports the same context.
        status, got = srv.post("/v1/chat/completions", {"messages": edge, "temperature": 0})
        context = got["context"]
        assert status == 200 and got["choices"][0]["finish_reason"] == "stop" and got["usage"]["completion_tokens"] > 9, (status, got)
        assert context["dropped_messages"] == 2 and context["dropped_tokens"] > 0 and context["at_marker"] is True and got["usage"]["prompt_tokens"] == len(reasoning_render([system, edge[-1]])), (got,)
        health = srv.get("/v1/health")["requests"]["since_start"]
        assert health["shifts"] == 1 and health["shifted_tokens"] == context["dropped_tokens"], health
        events = srv.stream("/v1/chat/completions", {"messages": edge, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}})
        assert events[-1] is None and events[-2]["context"] == context, (events[-2], context)
        health = srv.get("/v1/health")["requests"]["since_start"]
        assert health["shifts"] == 2 and health["shifted_tokens"] == 2 * context["dropped_tokens"], health
        # A cap that fits beside the prompt keeps every message, as before.
        status, got = srv.post("/v1/chat/completions", {"messages": edge, "max_tokens": 8, "temperature": 0})
        assert status == 200 and "dropped_tokens" not in got["context"], (status, got)
    finally:
        srv.close()
    srv = Server(model, "--kv-tokens", "128", "--context-overflow", "shift")
    cuts = []
    try:
        for turns in range(1, 7):
            messages = conversation(turns)
            status, got = srv.post("/v1/chat", {"messages": messages, "max_tokens": 16, "temperature": 0})
            assert status == 200 and got["text"] == reply, (turns, status, got)
            context = got["context"]
            assert context["limit"] == 128 and context["tokens"] == got["prompt_tokens"] + got["tokens"], (turns, got)
            dropped = context.get("dropped_messages", 0)
            cuts.append(dropped)
            if len(reasoning_render(messages)) + 16 <= 128:
                assert not dropped and "dropped_tokens" not in context, (turns, context)
                continue
            kept = [system] + messages[1 + dropped:]
            assert dropped and kept[1]["role"] == "user" and context["at_marker"] is True, (turns, context)
            assert got["prompt_tokens"] == len(reasoning_render(kept)) and context["dropped_tokens"] == len(reasoning_render(messages)) - len(reasoning_render(kept)), (turns, got)
            # A client that sends the kept messages itself gets the same reply for the same prompt, and nothing is dropped for it.
            status, own = srv.post("/v1/chat", {"messages": kept, "max_tokens": 16, "temperature": 0})
            assert status == 200 and own["text"] == got["text"] and own["prompt_tokens"] == got["prompt_tokens"] and "dropped_messages" not in own["context"], (turns, own)
            # The compatible route cuts the same conversation alike and says so beside its usage.
            status, compat = srv.post("/v1/chat/completions", {"messages": messages, "max_tokens": 16, "temperature": 0})
            assert status == 200 and compat["context"] == context and compat["usage"]["prompt_tokens"] == got["prompt_tokens"], (turns, compat)
        # Turns 1 and 2 fit; 3 and 4 are cut at the same message, a step past the system message; 5 and 6 need a step more each.
        assert cuts[:2] == [0, 0] and cuts[2] == cuts[3] > 0 and cuts[3] < cuts[4] < cuts[5], cuts
        for path, key in (("/v1/generate", "prompt_tokens"), ("/v1/completions", "usage")):
            status, got = srv.post(path, {"prompt": text, "max_tokens": 4, "temperature": 0})
            # No end token in the text: the first 32 rows stay, half a step, and one step of 64 goes after them.
            kept = text[:32] + text[96:]
            status_own, own = srv.post(path, {"prompt": kept, "max_tokens": 4, "temperature": 0})
            assert status == 200 and status_own == 200, (path, got, own)
            assert got["context"] == {"tokens": len(kept) + 4, "limit": 128, "dropped_tokens": 64, "at_marker": False} and "dropped_tokens" not in own["context"], (path, got["context"], own["context"])
            if path == "/v1/generate":
                assert got["prompt_tokens"] == len(kept) and got["ids"] == own["ids"], (got, own)
            else:
                assert got["usage"]["prompt_tokens"] == len(kept) and got["choices"][0]["text"] == own["choices"][0]["text"], (got, own)
        # A prompt whose newest rows alone do not fit is refused under shift too: 100 tokens asked for leave 28 rows, and a step leaves 86.
        status, err = srv.post("/v1/generate", {"prompt": text, "max_tokens": 100})
        assert status == 413 and "no cut helps" in err["error"], (status, err)
    finally:
        srv.close()
    return cuts


# A vocabulary of printable characters, every byte from ! to ~, then the line feed and the end of text, so a random model's reply is text of one token a character.
SHIFT_VOCAB = [chr(b) for b in range(33, 127)] + [build_byte_vocab()[10], "<|endoftext|>"]
SHIFT_CONFIG = dict(f32.CONFIG, context_length=512)


def first_stop(full, lo, hi):
    """The shortest text of `full` that starts before `hi` and ends after `lo` and occurs nowhere earlier, with where it starts: a stop text that ends a reply there."""
    for length in range(2, 40):
        for start in range(max(0, lo - length + 1), hi):
            text = full[start:start + length]
            if start + length > lo and len(text) == length and full.find(text) == start:
                return start, text
    raise AssertionError("no stop text found between %d and %d in %r" % (lo, hi, full))


def check_reply_shift(model):
    """A reply that reaches what a request may hold while it is written (docs/SERVER.md, A reply that reaches the context), on a random tiny model of a printable vocabulary and a request limit of 128 (a pool of 128), so a shift keeps at most 112 rows and drops in steps of 64.
    Under refuse an uncapped reply that ignores the end of text ends with length at the limit; under --context-overflow shift it goes on as one reply, each part the reply a client gets for the history the same cut keeps, until a stop text, one that spans a shift included.
    Returns the shifts the server counted."""
    f32.write_model(model, f32.tensors(False, seed=1, config=SHIFT_CONFIG, vocab=len(SHIFT_VOCAB)), PLAIN_TEMPLATE, len(SHIFT_VOCAB) - 1, config=SHIFT_CONFIG, tokens=SHIFT_VOCAB)
    limit, step = 128, 64
    prompt = "Tell+me+a+story:"
    system, first, answer, newest = {"role": "system", "content": "s"}, {"role": "user", "content": "abcdefgh"}, {"role": "assistant", "content": "xyzw"}, {"role": "user", "content": "ef"}
    messages = [system, first, answer, newest]
    srv = Server(model, "--kv-tokens", "128", "--context-overflow", "shift")
    try:
        # The reply a client gets for `history` as its prompt, run to the limit, with each token's log-probability; one token a character, so a text is its ids.
        values = {}

        def part(history):
            got = post_ok(srv, "/v1/generate", {"prompt": history, "max_tokens": limit - len(history), "temperature": 0, "ignore_eos": True, "logprobs": True})
            assert got["prompt_tokens"] == len(history) and got["tokens"] == len(got["text"]) == len(got["logprobs"]) == limit - len(history), got
            values[history] = got["logprobs"]
            return got["text"]

        # A text prompt holds no end token, so each shift keeps the first 32 rows, half a step, and drops the step after them (cut_rows).
        text, history, bounds, logprobs = "", prompt, [], []
        for _ in range(3):
            more = part(history)
            text += more
            logprobs += values[history]
            bounds.append(len(text))
            history = (history + more)[:32] + (history + more)[32 + step:]
        # A chat keeps its system message and its newest user message on the first shift, the earlier turn dropped; then the reply alone is past the room, so each shift drops a step of its oldest rows.
        whole, kept = reasoning_render(messages), reasoning_render([system, newest])
        chat = part(whole)
        assert len(kept) + len(chat) <= limit - limit // 8, (len(kept), len(chat))
        chat += part(kept + chat)
        assert len(kept) + len(chat) == limit and len(kept) + len(chat) - step <= limit - limit // 8, len(chat)
        chat_bound = len(chat)
        chat += part(kept + chat[step:])
        shifts = srv.get("/v1/health")["requests"]["since_start"]["shifts"]
        assert shifts == 0, shifts

        # A stop text past the second shift ends each route's reply there, whole and streamed, its tokens counted through the stop and its context the last part's.
        # Its log-probabilities run on unbroken across both shifts, each the value of its part's reply alone, at offsets one character apart.
        at, stop = first_stop(text, bounds[1] + 4, bounds[2])
        body = {"prompt": prompt, "temperature": 0, "ignore_eos": True, "stop": [stop]}
        status, got = srv.post("/v1/completions", dict(body, logprobs=1))
        assert status == 200 and got["choices"][0]["finish_reason"] == "stop" and got["choices"][0]["text"] == text[:at], (status, got, text[:at])
        tail = at + len(stop) - bounds[1]
        lp = got["choices"][0]["logprobs"]
        assert lp["tokens"] == list(text[:at + len(stop)]) and lp["token_logprobs"] == logprobs[:at + len(stop)] and lp["text_offset"] == list(range(at + len(stop))), lp
        assert len(lp["top_logprobs"]) == at + len(stop) and all(len(top) == 1 for top in lp["top_logprobs"]), lp["top_logprobs"]
        assert got["usage"]["completion_tokens"] == at + len(stop) and got["usage"]["prompt_tokens"] == len(prompt), got["usage"]
        assert got["context"] == {"tokens": 64 + tail, "limit": limit, "dropped_tokens": 2 * step, "at_marker": False, "reply_shifts": 2}, got["context"]
        # Without drafts every token is a step's, so the timings count every part's passes, not the first part's alone.
        t = got["timings"]
        assert t["steps"] == got["usage"]["completion_tokens"] and t["verifies"] == 0 and 0 <= t["pass_ms"] <= t["predicted_ms"], t
        events = srv.stream("/v1/completions", dict(body, stream=True))
        chunks = [e for e in events if e and e.get("choices")]
        assert events[-1] is None and len({e["id"] for e in chunks}) == 1 and "".join(e["choices"][0]["text"] for e in chunks) == text[:at], events
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop", chunks[-1]
        # A stop text that begins in the first part and ends in the second ends the reply at its start.
        at, stop = first_stop(text, bounds[0], bounds[0])
        status, got = srv.post("/v1/completions", dict(body, stop=[stop]))
        assert status == 200 and got["choices"][0]["finish_reason"] == "stop" and got["choices"][0]["text"] == text[:at] and got["context"]["reply_shifts"] == 1, (status, got, text[:at])
        # The chat route the same: one turn dropped on the first shift, a step of the reply on the second.
        at, stop = first_stop(chat, chat_bound + 4, len(chat))
        status, got = srv.post("/v1/chat/completions", {"messages": messages, "temperature": 0, "ignore_eos": True, "stop": [stop]})
        assert status == 200 and got["choices"][0]["finish_reason"] == "stop" and got["choices"][0]["message"]["content"] == chat[:at], (status, got, chat[:at])
        context = got["context"]
        assert context["dropped_messages"] == 2 and context["dropped_tokens"] == (len(whole) - len(kept)) + step and context["reply_shifts"] == 2, context
        assert got["usage"]["prompt_tokens"] == len(whole) and got["usage"]["completion_tokens"] == at + len(stop), got["usage"]
        # The next turn is the conversation the client sends, the shifted reply in it whole, cut as any prompt is: its reply and prompt those of the kept messages sent alone, with no shift of its own.
        follow = messages + [{"role": "assistant", "content": chat[:at]}, {"role": "user", "content": "gh"}]
        status, turn = srv.post("/v1/chat", {"messages": follow, "max_tokens": 8, "temperature": 0})
        assert status == 200 and "reply_shifts" not in turn["context"], (status, turn)
        own = [system] + follow[1 + turn["context"]["dropped_messages"]:]
        assert own[1]["role"] == "user" and turn["prompt_tokens"] == len(reasoning_render(own)), (turn, own)
        status, alone = srv.post("/v1/chat", {"messages": own, "max_tokens": 8, "temperature": 0})
        assert status == 200 and alone["ids"] == turn["ids"] and "dropped_messages" not in alone["context"], (alone, turn)
        health = srv.get("/v1/health")["requests"]
        assert health["now"]["active"] == 0 and health["since_start"]["shifts"] == 8, health
        shifts = health["since_start"]["shifts"]
    finally:
        srv.close()
    # Under refuse the same reply ends with length at the limit, as before.
    srv = Server(model, "--kv-tokens", "128")
    try:
        status, got = srv.post("/v1/completions", {"prompt": prompt, "temperature": 0, "ignore_eos": True})
        assert status == 200 and got["choices"][0]["finish_reason"] == "length" and got["choices"][0]["text"] == text[:bounds[0]] and "reply_shifts" not in got["context"], (status, got)
    finally:
        srv.close()
    # The CLI's reply ends at the model's context of 512 as the server's does there, a -n past it cut to the room.
    srv = Server(model)
    try:
        limit = srv.get("/v1/health")["server"]["request_tokens"]
        got = post_ok(srv, "/v1/generate", {"prompt": prompt * 31, "max_tokens": 1000, "temperature": 0, "ignore_eos": True})
        assert limit == 512 and got["prompt_tokens"] + got["tokens"] == limit, (limit, got)
    finally:
        srv.close()
    assert cli_greedy_text(model, prompt * 31, 1000, ["--ignore-eos"]) == got["text"], got
    return shifts


def check_tool_calls_real(model):
    """The Qwen3 fixture asked for the weather with a weather tool, greedy, calls it as the template's JSON format writes a call, which the compatible route gives as a call whole and streamed with finish_reason tool_calls; sent back with the tool's result, the call gets an answer."""
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "The current weather in a city.",
              "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}}, "required": ["city"]}}}]
    ask = [{"role": "user", "content": "What is the weather in Paris right now?"}]
    body = {"messages": ask, "tools": tools, "temperature": 0, "max_tokens": 400}
    srv = Server(model, "--kv-tokens", "4096")
    try:
        began = time.time()
        status, got = srv.post("/v1/chat/completions", body)
        choice = got["choices"][0]
        assert choice["message"].get("tool_calls"), ("no tool call in the reply", status, "%.1f s" % (time.time() - began), got)
        [call] = choice["message"]["tool_calls"]
        assert status == 200 and choice["finish_reason"] == "tool_calls" and call["function"]["name"] == "get_weather", got
        assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}, call
        events = srv.stream("/v1/chat/completions", dict(body, stream=True))
        pieces = [t for e in events if e and e.get("choices") for t in e["choices"][0]["delta"].get("tool_calls", [])]
        assert "".join(t["function"]["arguments"] for t in pieces) == call["function"]["arguments"], pieces
        back = {"role": "assistant", "content": choice["message"]["content"], "tool_calls": [call]}
        result = {"role": "tool", "tool_call_id": call["id"], "content": "{\"temperature_c\": 21, \"sky\": \"clear\"}"}
        status, again = srv.post("/v1/chat/completions", dict(body, messages=ask + [back, result]))
        answer = again["choices"][0]
        assert status == 200 and answer["finish_reason"] == "stop" and "21" in answer["message"]["content"] and "tool_calls" not in answer["message"], again
        return call["function"]["arguments"], answer["message"]["content"]
    finally:
        srv.close()


def check_long_lookup(model, excerpt):
    """A reply that copies its prompt, served with lookup drafts of up to 127 tokens of which a pass verifies 63, gives generate's greedy text without drafts and with the same drafts, and drafts are fed and kept.
    How deep they go follows the passes' measured times, so server-spec's unpriced long-draft case holds the drafts past the 63rd."""
    # Twice the excerpt and the start of a third copy: the reply goes on copying, so its lookups find long drafts.
    prompt = excerpt + "\n\n" + excerpt + "\n\n" + excerpt[:excerpt.rfind(" ", 0, 300)]
    n, flags = 512, ["--drafter", "lookup", "--draft-max", "127"]
    srv = Server(model, *flags)
    try:
        status, reply = srv.post("/v1/generate", {"prompt": prompt, "max_tokens": n, "temperature": 0})
        assert status == 200, reply
        positions = srv.wait(lambda h: h["requests"]["now"]["active"] == 0, "the lookup request stayed active")["drafting"]["since_start"]["by_position"]
    finally:
        srv.close()
    plain = cli_greedy_text(model, prompt, n)
    assert reply["text"] == plain, (reply["text"], plain)
    drafted = cli_greedy_text(model, prompt, n, flags)
    assert drafted == plain, (drafted, plain)
    kept = sum(row["kept"] for row in positions)
    assert 0 < len(positions) <= 127 and kept > 0, positions
    return len(positions), kept


def check_context_overflow_real(model, excerpt):
    """The same on the real model, whose template ends every turn with the tokenizer's end token, on a pool of 2048 tokens: a chat that grows past it keeps answering, its cuts at turn ends, and the turn after a cut reuses what the cut turn read, the cut being at the same message; a text prompt in the chat format is cut at a turn end with its leading turn kept.
    The pool is that large so that a kept window is past 449 tokens, where a device's tile takes one split whatever the length and a follow-up may fork the rows."""
    srv = Server(model, "--kv-tokens", "2048", "--max-seqs", "2", "--context-overflow", "shift")
    try:
        messages = [{"role": "system", "content": "You answer in a few words."}]
        cuts, reused = [], []
        for turn in range(14):
            messages.append({"role": "user", "content": (excerpt * 8)[turn * 900:(turn + 1) * 900]})
            status, got = srv.post("/v1/chat", {"messages": messages, "max_tokens": 16, "temperature": 0})
            assert status == 200, (turn, got)
            cuts.append(got["context"].get("dropped_messages", 0))
            reused.append(got["reused_tokens"])
            assert got["context"].get("at_marker", True) is True and got["context"]["tokens"] <= 2048, (turn, got["context"])
            if cuts[-1]:
                assert messages[1 + cuts[-1]]["role"] == "user", (turn, cuts)
            messages.append({"role": "assistant", "content": got["text"]})
        assert max(cuts) > 0, cuts
        # A turn cut at the message the turn before it was cut at shares that turn's prompt and reply, and reuses them.
        again = [t for t in range(1, len(cuts)) if cuts[t] and cuts[t] == cuts[t - 1]]
        assert again and all(reused[t] > 0 for t in again), (cuts, reused)
        # A text prompt in the chat format: the leading turn stays and the cut is at a turn's end.
        turn = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\nYes.<|im_end|>\n"
        text = "<|im_start|>system\nYou answer in a few words.<|im_end|>\n" + "".join(turn % (excerpt * 8)[k * 400:(k + 1) * 400] for k in range(24)) + "<|im_start|>user\nAnd then?<|im_end|>\n<|im_start|>assistant\n"
        ids = srv.post("/v1/tokenize", {"text": text})[1]["tokens"]
        end = srv.post("/v1/tokenize", {"text": "<|im_end|>"})[1]["tokens"][0]
        points = [i + 1 for i, t in enumerate(ids) if t == end]
        assert len(ids) > 2048 and len(points) == 50, (len(ids), len(points))
        lead, kept = points[0], None
        for j in range(1, 8):
            later = [p for p in points if p >= lead + j * 1024]
            if later and lead + len(ids) - later[0] + 8 <= 2048:
                kept = lead + len(ids) - later[0]
                break
        status, got = srv.post("/v1/generate", {"prompt": text, "max_tokens": 8, "temperature": 0})
        assert status == 200 and kept and got["prompt_tokens"] == kept and got["context"]["dropped_tokens"] == len(ids) - kept and got["context"]["at_marker"] is True, (got, kept, len(ids))
    finally:
        srv.close()
    return cuts


def check_no_turns_line(model):
    """A server that cannot let uncapped requests take turns at the pool's edge says so as it starts (docs/SERVER.md, turns at the pool's edge): given no host memory for evicted prefixes the line names the flag and both sizes; given a tier that holds a history, or on the CPU at its default, where there is nothing to size, it says nothing."""
    def lines(*flags):
        srv = Server(model, *flags)
        try:
            srv.log.seek(0)
            return [line for line in srv.log.read().splitlines() if "do not take turns" in line]
        finally:
            srv.close()

    none = lines("--host-cache-bytes", "0")
    assert len(none) == 1 and "--host-cache-bytes" in none[0] and "holds 0 MiB" in none[0], none
    # Given a tier that holds a history, the server takes turns and says nothing, wherever its caches are.
    assert lines("--host-cache-bytes", str(1 << 30)) == []
    # A size with a unit reads as the same bytes: 1gib is 1 << 30 and 0kib is 0.
    assert lines("--host-cache-bytes", "1gib") == [] and lines("--host-cache-bytes", "0kib") == none
    # At its default a server with its caches on the CPU keeps no host memory and has nothing to size, so it says nothing; one on a device says something only if its default tier is too small.
    if os.environ.get("LLMX_DEVICE") in (None, "", "cpu"):
        assert lines() == []


# A template's opening that raises for a conversation without a user message, as the Qwen 3.5 templates and the official 3.6 and 3.8 templates raise.
NEEDS_USER = ("{%- set ns = namespace(user=false) %}{%- for m in messages %}{%- if m.role == 'user' %}{%- set ns.user = true %}{%- endif %}{%- endfor %}"
              "{%- if not ns.user %}{{- raise_exception('No user query found in messages.') }}{%- endif %}")
# A template that ends each message with the end token but a tool result followed by another, as the Qwen templates put a run of tool results in one turn.
TOOL_RUN_TEMPLATE = ("{% for m in messages %}{{ m.role }}:{{ m.content * 3 }}"
                     "{% if loop.last or m.role != 'tool' or messages[loop.index0 + 1].role != 'tool' %}<|endoftext|>{% endif %}{% endfor %}"
                     "{% if add_generation_prompt %}|assistant:\n{% endif %}")


# A template that writes a system block of its own, ended by the end token, where the conversation has none, as the Qwen 3.8 templates write their reasoning instructions, then each message ended by the end token.
OWN_BLOCK_TEMPLATE = ("{% if messages[0].role != 'system' %}own:block<|endoftext|>{% endif %}"
                      "{% for m in messages %}{{ m.role }}:{{ m.content * 3 }}<|endoftext|>{% endfor %}"
                      "{% if add_generation_prompt %}|assistant:\n{% endif %}")


def ask_bound(count):
    """The most parts a cut renders to place the ends of `count` messages: the probe of the template's own end tokens, the head, two searches by halving and the turn start before the first that fits (server/context_cut.hpp)."""
    return 2 * ((count).bit_length() + 1) + 3


def check_message_ends(model):
    """Where a cut under --context-overflow shift finds each message's end (docs/SERVER.md, A prompt larger than the context), on the synthetic reasoning model and a pool of 128 tokens.
    The end tokens give the ends where they number the messages and the template's own: a template that writes a system block of its own where the conversation has none, as the Qwen 3.8 templates do, is placed by them and one small render, its cut line says, with and without a system message.
    Where they do not, as when tool results share an end token or a template writes none, the cut renders only a few parts found by halving, never one a message, and a part the template refuses, the system message alone under a template that asks for a user message, as the Qwen 3.5 templates and the official 3.6 and 3.8 ones raise, is placed by the end tokens, where that raise was answered 500.
    Each cut chat's reply and prompt are those of the kept messages sent alone, and under a template whose tool results share an end token the cuts are those of the same template without the raise.
    The request line counts from the request's reading, so its time to first token holds the render, the tokenizer and the cut, and the compatible routes' timings give that part as prepared_ms."""
    system = {"role": "system", "content": "s"}
    reply = REASONING_REPLY.decode()

    def cut_lines(srv):
        return [line for line in srv.log_lines() if line.startswith("server: a prompt of")]

    def chat(template, tools, lead=True, turns=6):
        f32.write_model(model, reasoning_tensors(), template, f32.VOCAB - 1, config=REASONING_CONFIG, control=(f32.VOCAB - 1,))
        messages, cuts, prompts, renders = [system] if lead else [], [], [], []
        srv = Server(model, "--kv-tokens", "128", "--context-overflow", "shift")
        try:
            for turn in range(turns):
                if turn:
                    messages.append({"role": "assistant", "content": reply})
                    if tools:
                        messages += [{"role": "tool", "content": "t"}, {"role": "tool", "content": "u"}]
                messages.append({"role": "user", "content": "abcd"})
                if turn < turns - 2 and turns > 6:
                    continue
                seen = len(cut_lines(srv))
                status, got = srv.post("/v1/chat", {"messages": messages, "max_tokens": 16, "temperature": 0})
                assert status == 200 and got["text"] == reply, (turn, status, got)
                dropped = got["context"].get("dropped_messages", 0)
                cuts.append(dropped)
                prompts.append(got["prompt_tokens"])
                if not dropped:
                    continue
                [line] = cut_lines(srv)[seen:]
                found = re.search(r"its messages' ends found in (\d+) renders?", line)
                assert found, line
                renders.append((int(found.group(1)), len(messages)))
                kept = ([system] if lead else []) + messages[(1 if lead else 0) + dropped:]
                status, own = srv.post("/v1/chat", {"messages": kept, "max_tokens": 16, "temperature": 0})
                assert kept[1 if lead else 0]["role"] == "user" and status == 200 and own["text"] == got["text"] and own["prompt_tokens"] == got["prompt_tokens"], (turn, own)
            status, err = srv.post("/v1/chat", {"messages": [system], "max_tokens": 4})
            assert (status == 400 and "No user query found in messages." in err["error"]) == template.startswith(NEEDS_USER), (status, err)
            status, got = srv.post("/v1/chat/completions", {"messages": messages, "max_tokens": 4, "temperature": 0})
            assert status == 200 and got["timings"]["prepared_ms"] >= 0, got
            [request] = [line for line in srv.log_lines() if line.startswith("request:")][-1:]
            timed = re.search(r"(\d+) ms preparing, (\d+) ms queued, (\d+) ms to first token", request)
            assert timed and int(timed.group(3)) >= int(timed.group(1)) + int(timed.group(2)) - 1, request
        finally:
            srv.close()
        return cuts, prompts, renders, len(messages)

    plain = chat(NEEDS_USER + PLAIN_TEMPLATE, False)
    assert plain[0][2] > 0 and all(r <= ask_bound(n) for r, n in plain[2]), plain
    refused = chat(NEEDS_USER + TOOL_RUN_TEMPLATE, True)
    rendered = chat(TOOL_RUN_TEMPLATE, True)
    assert refused[:2] == rendered[:2] and refused[0][-1] > 0, (refused, rendered)
    own = [chat(OWN_BLOCK_TEMPLATE, False, lead) for lead in (False, True)]
    assert all(o[2] and {r for r, _ in o[2]} == {1} for o in own), own
    # A long chat whose tool results share an end token: the cut renders a few parts, not one a message.
    long = chat(TOOL_RUN_TEMPLATE, True, turns=60)
    assert long[2] and all(r <= ask_bound(n) and 4 * r < n for r, n in long[2]), long
    return plain[0], refused[0], [r for r, _ in long[2]], long[3]


# Each message ended by the end token, a tool's result as any other.
AGENT_TEMPLATE = ("{% for m in messages %}{{ m.role }}:{{ m.content * 3 }}<|endoftext|>{% endfor %}"
                  "{% if add_generation_prompt %}|assistant:\n{% endif %}")


def check_agent_turn_cut(model):
    """An agent's newest turn larger than what a request may hold, under --context-overflow shift (docs/SERVER.md, A prompt larger than the context), on the synthetic reasoning model and a pool of 128 tokens.
    The whole-turn cut finds nothing, so the oldest whole tool exchanges of that turn go after the earlier turns, the system message and the newest user message staying: an assistant message with its calls, a parallel pair among them, and every result after it go together, the kept prompt fits and is the prompt of the kept messages sent alone, and a turn that grows by an exchange within a step keeps its cut.
    A turn whose system and user messages alone do not fit, and one whose newest exchange alone does not, are refused, each saying which."""
    f32.write_model(model, reasoning_tensors(), AGENT_TEMPLATE, f32.VOCAB - 1, config=REASONING_CONFIG, control=(f32.VOCAB - 1,))
    reply = REASONING_REPLY.decode()
    system = {"role": "system", "content": "s"}

    def exchange(i, parallel=False):
        ids = ["c%d" % i] + (["d%d" % i] if parallel else [])
        calls = [{"id": c, "type": "function", "function": {"name": "f", "arguments": "{}"}} for c in ids]
        return [{"role": "assistant", "content": "c", "tool_calls": calls}] + [{"role": "tool", "tool_call_id": c, "content": "rrrr"} for c in ids]

    def agent(exchanges, user="abcd", last=None):
        messages = [system, {"role": "user", "content": "ab"}, {"role": "assistant", "content": "o"}, {"role": "user", "content": user}]
        for i in range(exchanges):
            messages += exchange(i, parallel=i == 3)
        if last:
            messages[-1]["content"] = last
        return messages

    srv = Server(model, "--kv-tokens", "128", "--context-overflow", "shift")
    froms = []
    try:
        for exchanges in range(5, 10):
            messages = agent(exchanges)
            status, got = srv.post("/v1/chat", {"messages": messages, "max_tokens": 16, "temperature": 0})
            assert status == 200 and got["text"] == reply, (exchanges, status, got)
            context = got["context"]
            dropped = context["dropped_messages"]
            # The earlier turn goes whole, then the newest turn's oldest exchanges: the kept messages are the system message, the newest user message and the messages from an assistant message on.
            begin = 4 + dropped - 2
            kept = [system, messages[3]] + messages[begin:]
            assert dropped > 2 and messages[begin]["role"] == "assistant" and context["at_marker"] is True, (exchanges, dropped)
            calls = {c["id"] for m in kept for c in m.get("tool_calls", [])}
            assert all(m["tool_call_id"] in calls for m in kept if m["role"] == "tool"), (exchanges, kept)
            assert got["prompt_tokens"] + 16 <= 128 and context["tokens"] == got["prompt_tokens"] + got["tokens"], (exchanges, got)
            status, own = srv.post("/v1/chat", {"messages": kept, "max_tokens": 16, "temperature": 0})
            assert status == 200 and own["text"] == got["text"] and own["prompt_tokens"] == got["prompt_tokens"] and "dropped_messages" not in own["context"], (exchanges, own)
            status, compat = srv.post("/v1/chat/completions", {"messages": messages, "max_tokens": 16, "temperature": 0})
            assert status == 200 and compat["context"] == context, (exchanges, compat)
            froms.append(begin)
        # A turn that grows by an exchange keeps its cut while the growth stays within a step, so the kept prefix is read once.
        assert froms == sorted(froms) and len(set(froms)) < len(froms), froms
        for messages, why in ((agent(6, user="a" * 40), "newest user message alone"), (agent(6, last="r" * 40), "newest tool exchange alone")):
            status, err = srv.post("/v1/chat", {"messages": messages, "max_tokens": 16})
            assert status == 413 and why in err["error"], (why, status, err)
    finally:
        srv.close()
    return froms


def check_no_turns_whole_block(model):
    """On a model whose 512-token context and 128-token pool hold one whole block, a tier of 1 MiB holds no copy of it (a copy is whole 64 MiB slabs), so the line says turns are off and names both sizes; one of 64 MiB holds it and says nothing."""
    def lines(size):
        srv = Server(model, "--kv-tokens", "128", "--host-cache-bytes", str(size))
        try:
            srv.log.seek(0)
            return [line for line in srv.log.read().splitlines() if "take turns" in line]
        finally:
            srv.close()

    small = lines(1 << 20)
    assert len(small) == 1 and "do not take turns" in small[0] and "holds 1 MiB" in small[0] and "takes 64 MiB" in small[0], small
    assert lines(64 << 20) == []


def volatile(text):
    """A reply with its completion/request IDs and timings blanked, the bytes in which repeated compatible requests may differ."""
    text = re.sub(r'"id":"(chat)?cmpl-[0-9-]+"', '"id":""', text)
    return re.sub(r'"timings":\{[^{}]*\}', '"timings":{}', text)


def strip_logprobs(value):
    """A parsed reply or event without the fields logprobs add."""
    if isinstance(value, dict):
        return {k: strip_logprobs(v) for k, v in value.items() if k not in ("logprobs", "top_logprobs", "logprob")}
    if isinstance(value, list):
        return [strip_logprobs(v) for v in value]
    return value


def check_top(chosen, top, what):
    """A position's most likely tokens under greedy: TOP of them, most likely first, the first being the sampled token with its value."""
    values = [t["logprob"] for t in top]
    assert len(top) == TOP and values == sorted(values, reverse=True) and all(v <= 0 for v in values), (what, top)
    assert chosen["logprob"] == max(values), (what, chosen, top)


def logprob_cases(prompt, n, chat):
    """Each logprobs route: its path, a greedy body that asks for none, the fields that ask for them and fields that ask for none by name."""
    ask = {"logprobs": True, "top_logprobs": TOP}
    cases = [("/v1/generate", {"prompt": prompt, "max_tokens": n, "temperature": 0}, ask, {"logprobs": False, "top_logprobs": 0}),
             ("/v1/completions", {"prompt": prompt, "max_tokens": n, "temperature": 0}, {"logprobs": TOP}, {"logprobs": None})]
    if chat:
        messages = [{"role": "user", "content": prompt}]
        cases += [("/v1/chat", {"messages": messages, "max_tokens": n, "temperature": 0}, ask, {"logprobs": None}),
                  ("/v1/chat/completions", {"messages": messages, "max_tokens": n, "temperature": 0}, ask, {"logprobs": False})]
    return cases


def logprob_values(path, reply):
    """The sampled tokens' values of a whole reply, in order, whatever the route's shape."""
    if path in ("/v1/generate", "/v1/chat"):
        return reply["logprobs"]
    if path == "/v1/completions":
        return reply["choices"][0]["logprobs"]["token_logprobs"]
    return [e["logprob"] for e in reply["choices"][0]["logprobs"]["content"]]


def check_logprob_shape(path, reply, ids):
    """A whole reply's logprobs in its route's shape, one entry per sampled token, greedy's token the most likely at each."""
    if path in ("/v1/generate", "/v1/chat"):
        assert len(reply["logprobs"]) == len(reply["top_logprobs"]) == len(ids), reply
        for i, (value, top) in enumerate(zip(reply["logprobs"], reply["top_logprobs"])):
            check_top({"logprob": value}, top, (path, i))
            assert top[0]["id"] == ids[i], (path, i, top, ids[i])
        return
    choice = reply["choices"][0]
    count = reply["usage"]["completion_tokens"]
    if path == "/v1/completions":
        lp = choice["logprobs"]
        text = choice["text"]
        assert len(lp["tokens"]) == len(lp["token_logprobs"]) == len(lp["top_logprobs"]) == len(lp["text_offset"]) == count, lp
        for i, (value, top) in enumerate(zip(lp["token_logprobs"], lp["top_logprobs"])):
            # The listed tokens and the sampled one, which greedy's always is.
            assert len(top) <= TOP + 1 and lp["tokens"][i] in top and top[lp["tokens"][i]] == value == max(top.values()), (i, value, top)
        offsets = lp["text_offset"]
        assert offsets == sorted(offsets) and (not offsets or offsets[0] == 0) and all(o <= len(text) for o in offsets), offsets
        if not any(t.startswith("bytes:") for t in lp["tokens"]):
            assert "".join(lp["tokens"]) == text, (lp["tokens"], text)
            assert all(text[o:].startswith(t) for o, t in zip(offsets, lp["tokens"])), (offsets, lp["tokens"])
        return
    assert set(choice["logprobs"]) == {"content", "refusal"} and choice["logprobs"]["refusal"] is None, choice["logprobs"]
    content = choice["logprobs"]["content"]
    assert len(content) == count, content
    for i, entry in enumerate(content):
        assert set(entry) == {"token", "logprob", "bytes", "top_logprobs"}, entry
        assert all(set(t) == {"token", "logprob", "bytes"} for t in entry["top_logprobs"]), entry
        check_top(entry, entry["top_logprobs"], (path, i))
        assert entry["top_logprobs"][0]["bytes"] == entry["bytes"], entry
    # The tokens are the whole reply, its reasoning included, so they give the message it splits into.
    whole = b"".join(bytes(e["bytes"]) for e in content)
    try:
        assert split_reply(whole.decode("utf-8")) == choice["message"], (whole, choice["message"])
    except UnicodeDecodeError:
        pass  # a reply ending inside a character holds bytes its text replaced


def stream_logprobs(path, events):
    """A stream's logprobs gathered as a whole reply holds them: the native values and top lists, the completions route's lists, or the chat route's content."""
    tokens = [e for e in events if e and "choices" not in e and "id" in e]
    if path in ("/v1/generate", "/v1/chat"):
        return {"logprobs": [e["logprob"] for e in tokens], "top_logprobs": [e["top_logprobs"] for e in tokens]}
    chunks = [e for e in events if e and e.get("choices")]
    lists = [c["choices"][0]["logprobs"] for c in chunks]
    # A chunk that carries no token carries null.
    carried = [lp for lp in lists if lp is not None]
    if path == "/v1/completions":
        assert all(len(lp["tokens"]) == 1 for lp in carried), carried
        return {k: [v for lp in carried for v in lp[k]] for k in ("tokens", "token_logprobs", "top_logprobs", "text_offset")}
    assert all(len(lp["content"]) == 1 and lp["refusal"] is None for lp in carried), carried
    return {"content": [e for lp in carried for e in lp["content"]], "refusal": None}


def check_logprobs(srv, prompts, n, chat):
    """Logprobs on each route, whole and streamed.
    A reply that does not ask for them, or asks for none by name, is byte-identical to the reply of the request that never names them, apart from a compatible reply's id and timings.
    A reply that asks has that reply's ids and text, repeats byte for byte, lists each position's most likely tokens with greedy's token first, and the stream carries the whole reply's values.
    Every route gives one prompt the same values, and each prompt the values it gets alone when four run at once."""
    by_route = {}
    for path, base, ask, off in logprob_cases(prompts[0], n, chat):
        plain = volatile(srv.raw(path, base))
        assert volatile(srv.raw(path, dict(base, **off))) == plain, (path, off)
        first = volatile(srv.raw(path, dict(base, **ask)))
        assert volatile(srv.raw(path, dict(base, **ask))) == first, (path, "values differ run to run")
        reply = json.loads(first)
        assert strip_logprobs(reply) == json.loads(plain), (path, reply)
        check_logprob_shape(path, reply, reply.get("ids"))
        by_route[path] = logprob_values(path, reply)

        # Streamed, the same bytes without logprobs, and with them the whole reply's values chunk by chunk.
        plain_events = [volatile(p) for p in srv.stream_raw(path, dict(base, stream=True))]
        assert [volatile(p) for p in srv.stream_raw(path, dict(base, stream=True, **off))] == plain_events, (path, "stream", off)
        events = [None if p == "[DONE]" else json.loads(volatile(p)) for p in srv.stream_raw(path, dict(base, stream=True, **ask))]
        assert [strip_logprobs(e) for e in events] == [None if p == "[DONE]" else json.loads(p) for p in plain_events], (path, "stream")
        gathered = stream_logprobs(path, events)
        if path in ("/v1/generate", "/v1/chat"):
            assert gathered == {"logprobs": reply["logprobs"], "top_logprobs": reply["top_logprobs"]}, (path, gathered)
        else:
            assert gathered == reply["choices"][0]["logprobs"], (path, gathered, reply["choices"][0]["logprobs"])
    # The completions route reads the prompt /v1/generate reads and the chat routes render the same one, so their values are the same.
    assert by_route["/v1/completions"] == by_route["/v1/generate"], by_route
    if chat:
        assert by_route["/v1/chat/completions"] == by_route["/v1/chat"], by_route

    # The most a request may list, and the refusals, in each route's error shape.
    status, reply = srv.post("/v1/generate", {"prompt": prompts[0], "max_tokens": 2, "temperature": 0, "logprobs": True, "top_logprobs": 20})
    assert status == 200 and all(len(t) == 20 for t in reply["top_logprobs"]), (status, reply)
    for body, field in (({"logprobs": True, "top_logprobs": 21}, "top_logprobs"), ({"logprobs": True, "top_logprobs": -1}, "top_logprobs"),
                        ({"logprobs": "yes"}, "logprobs"), ({"top_logprobs": 3}, "top_logprobs")):
        status, err = srv.post("/v1/generate", dict({"prompt": "a", "max_tokens": 2}, **body))
        assert status == 400 and field in err["error"], (body, status, err)
    for body in ({"logprobs": 21}, {"logprobs": True}, {"logprobs": 1.5}):
        status, err = srv.post("/v1/completions", dict({"prompt": "a", "max_tokens": 2}, **body))
        assert status == 400 and "logprobs" in err["error"]["message"], (body, status, err)
    status, err = srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "a"}], "max_tokens": 2, "top_logprobs": 2})
    assert status == 400 and "top_logprobs" in err["error"]["message"], (status, err)

    # A seeded draw: the completions route's map holds the sampled token's text at every position, listed or not, and every route gives the draw's values, the native shape with no top_logprobs when none are asked for.
    drawn = {"prompt": prompts[0], "max_tokens": n, "temperature": 1.5, "penalty": 1.3, "seed": 11}
    status, native = srv.post("/v1/generate", dict(drawn, logprobs=True, top_logprobs=1))
    assert status == 200, native
    status, bare = srv.post("/v1/generate", dict(drawn, logprobs=True, top_logprobs=0))
    assert status == 200 and bare["ids"] == native["ids"] and bare["logprobs"] == native["logprobs"] and "top_logprobs" not in bare, bare
    for k in (1, 0):
        status, reply = srv.post("/v1/completions", dict(drawn, logprobs=k))
        assert status == 200, (k, reply)
        lp = reply["choices"][0]["logprobs"]
        assert lp["token_logprobs"] == native["logprobs"], (k, lp["token_logprobs"], native["logprobs"])
        for i, (token, value, top) in enumerate(zip(lp["tokens"], lp["token_logprobs"], lp["top_logprobs"])):
            assert top.get(token) == value and len(top) <= k + 1, (k, i, token, value, top)

    # Four at a time, where a pass holds one request's prompt rows beside another's decode rows, each request's values are the ones it gets alone.
    ask = {"max_tokens": n, "temperature": 0, "logprobs": True, "top_logprobs": TOP}
    alone = {p: srv.post("/v1/generate", dict(ask, prompt=p))[1] for p in prompts[:4]}
    results = {}
    def worker(p):
        results[p] = srv.post("/v1/generate", dict(ask, prompt=p))
    threads = [threading.Thread(target=worker, args=(p,)) for p in prompts[:4]]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for p in prompts[:4]:
        status, reply = results[p]
        assert status == 200 and reply == alone[p], (p, reply, alone[p])


def check_experts(directory):
    """/v1/health's experts object: null for a dense model, and for a routed one each mode's placement, and counts that are the picks of the rows the server ran.
    Returns the modes checked."""
    c = moe.CACHE_CONFIG
    layers, n, k, expert = 2, c["expert_count"], c["expert_used_count"], 3 * 64 * 16 * 4
    dense, model, profile = (os.path.join(directory, name) for name in ("experts-dense.gguf", "experts-moe.gguf", "experts \u00e9.routes"))
    f32.write_model(dense, f32.tensors(True))
    f32.write_model(model, moe.tensors(config=c), config=c, arch="qwen3moe")
    made = common.run_process(["route-profile", model, "ab", "--out", profile], cache="f32")
    assert made.returncode == 0, made.stderr.decode("utf-8", "replace")
    _, counts, _ = moe.read_profile(profile)

    def read(srv):
        e = srv.get("/v1/health")["experts"]
        assert list(e) == ["mode", "routed_layers", "experts_per_layer", "picks_per_token", "host_layers", "host_bytes", "profile", "devices", "since_start"], e
        assert (e["routed_layers"], e["experts_per_layer"], e["picks_per_token"]) == (layers, n, k), e
        assert all(list(d) == ["device", "experts", "resident", "slots", "slots_bytes"] for d in e["devices"]), e
        assert sum(d["experts"] for d in e["devices"]) == layers * n and all(d["resident"] + d["slots"] <= d["experts"] for d in e["devices"]), e
        assert sum(d["resident"] for d in e["devices"]) == (layers - e["host_layers"]) * n, e
        assert all(d["slots_bytes"] >= d["slots"] * expert and bool(d["slots_bytes"]) == bool(d["slots"]) for d in e["devices"]), e
        assert e["host_bytes"] in (0, e["host_layers"] * n * expert), e
        s = e["since_start"]
        assert list(s) == ["prompt", "decode", "read_bytes"] + (["read_ms"] if e["mode"] in ("cache", "homes") else []) + ["cpu_ms"] + (["links"] if e["mode"] in ("cache", "homes") else []), e
        if "links" in s:
            assert list(s["links"]) == ["disk_busy_ms", "disk_reads", "disk_peak", "devices"] and [d["device"] for d in s["links"]["devices"]] == [d["device"] for d in e["devices"] if d["slots"]], e
            for d in s["links"]["devices"]:
                for kind in ("prompt", "decode"):
                    link = d[kind]
                    assert list(link) == ["waves", "idle_ms", "fill_ms", "copy_ms", "disk_ms", "mixed", "held_ms"] and link["mixed"] <= link["waves"] and link["held_ms"] <= link["fill_ms"], e
        for kind in ("prompt", "decode"):
            assert list(s[kind]) == ["picks", "on_device", "on_cpu", "pulled"] and s[kind]["picks"] == s[kind]["on_device"] + s[kind]["on_cpu"], e
        assert s["read_bytes"] == (s["prompt"]["pulled"] + s["decode"]["pulled"]) * expert, e
        return e

    def served(mode, flags, host, slots=0, pulled=None, on_cpu=(0, 0), covered=None, warned=False):
        """One server under `flags`: a prompt of two tokens alone, whose picks the profile lists, then six greedy tokens after seven, then four requests at once; `on_cpu` is the layers whose picks of prompt and decode rows the CPU computes.
        The start's warm-up leaves the slots as the load filled them, so the first prompt pulls exactly `pulled`."""
        srv = Server(model, *flags)
        try:
            srv.log.seek(0)
            said = [line for line in srv.log.read().splitlines() if line.startswith("warning: the device slots hold")]
            assert len(said) == warned and all("--kv-tokens" in line for line in said), (flags, said)
            e = read(srv)
            assert (e["mode"], e["host_layers"], sum(d["slots"] for d in e["devices"])) == (mode, host, slots), (flags, e)
            assert (e["profile"] is None) == (covered is None), e
            if covered is not None:
                assert e["profile"]["file"] == os.path.basename(profile) and abs(e["profile"]["picks_covered"] - covered) < 1e-5, (covered, e)
            assert all(s[key] == 0 for s in (e["since_start"]["prompt"], e["since_start"]["decode"]) for key in s), e
            assert_fresh(srv.get("/v1/health"))

            def ask(prompt, tokens):
                status, reply = srv.post("/v1/generate", {"prompt": prompt, "max_tokens": tokens, "temperature": 0, "ignore_eos": True})
                assert status == 200 and len(reply["ids"]) == tokens, reply

            def counted(prompt, decode):
                s = read(srv)["since_start"]
                for kind, rows, cpu in (("prompt", prompt, on_cpu[0]), ("decode", decode, on_cpu[1])):
                    assert (s[kind]["picks"], s[kind]["on_cpu"]) == (rows * k * layers, rows * k * cpu), (flags, kind, rows, s)
                assert s["cpu_ms"] == 0 or any(on_cpu), (flags, s)
                return s

            ask("ab", 1)
            first = counted(2, 0)
            assert pulled is None or first["prompt"]["pulled"] == pulled, (flags, pulled, first)
            assert first["decode"]["pulled"] == 0, first
            ask("bcdefga", 6)
            counted(9, 5)
            threads = [threading.Thread(target=ask, args=(p * 4, 6)) for p in "cdef"]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            last = counted(25, 25)
            assert pulled != 0 or last["prompt"]["pulled"] + last["decode"]["pulled"] == 0 or mode == "host", (flags, last)
            return last
        finally:
            srv.close()

    srv = Server(dense)
    try:
        assert srv.get("/v1/health")["experts"] is None
        assert_fresh(srv.get("/v1/health"))
    finally:
        srv.close()
    served("device", [], 0, pulled=0)
    device = os.environ.get("LLMX_DEVICE", "cpu")
    if "cpu" in device.split(","):
        if "," in device:
            print("server: SKIP the experts object's modes host, cache and homes - --cpu-moe is refused on a split that names the CPU")
        return ["device"]
    served("host", ["--cpu-moe", "--expert-cache", "0"], 2, pulled=0, on_cpu=(2, 2))
    served("host", ["--n-cpu-moe", "1", "--expert-cache", "0"], 1, pulled=0, on_cpu=(1, 1))
    modes = ["device", "host"]
    if not all(d.startswith(("vulkan", "rocm", "cuda")) for d in device.split(",")):
        return modes
    if "," not in device:
        # A prompt of two tokens or more runs its host layers on the device, every expert of a layer copied there.
        served("host", ["--cpu-moe", "--moe-stream-from", "2"], 2, pulled=layers * n, on_cpu=(0, 2))
    if common.device_lacks_expert_cache(model):
        # Beside a model with a profile of its own the server passes the profile over at load and serves its experts from the CPU, where the profile named by its flag is refused.
        os.replace(profile, model + ".routes")
        served("host", ["--cpu-moe"], 2, pulled=0, on_cpu=(2, 2))
        named = common.run_process(["logits", model, "ab", "--cpu-moe", "--expert-profile", model + ".routes"], cache="f32")
        assert named.returncode != 0 and b"--expert-profile: the device has no expert cache" in named.stderr, named.stderr.decode("utf-8", "replace")
        print("server: SKIPPED the experts object of an expert cache, which the device does not keep")
        return modes
    cached = lambda slots: ["--expert-cache", str(layers * slots * expert)]
    # A layer with a slot for every expert holds them all from the load and pulls nothing; with a slot a layer fewer, one device's last layer goes without its last two experts, or each device's one layer without its last.
    served("cache", ["--cpu-moe"] + cached(n), 2, layers * n, pulled=0)
    # With no size named the free memory gives every expert its slot.
    served("cache", ["--cpu-moe"], 2, layers * n, pulled=0)
    # The first prompt pulls each of those it picks once, whatever the warm-up pulled.
    assert k * 2 < n - 1, "the two-token prompt may pick more experts than the slots hold"
    missed = sum(counts[l][e] > 0 for l, e in (((0, n - 1), (1, n - 1)) if "," in device else ((1, n - 2), (1, n - 1))))
    assert missed, "the two-token prompt picks no expert without a slot"
    served("cache", ["--cpu-moe"] + cached(n - 1), 2, layers * (n - 1), pulled=missed)
    assert served("cache", ["--cpu-moe"] + cached(3), 2, layers * 3)["decode"]["pulled"], "three slots of eight experts pulled nothing"

    def replies(flags):
        """What a server under `flags` gives ten prompts in turn, 12 greedy tokens each: their ids and log-probabilities."""
        srv = Server(model, *flags)
        try:
            out = []
            for prompt in ("ab", "bcdefga", "gfedcba", "cdcdefef", "ab", "fagebdc", "eeeeeeee", "gagagaga", "dcbafeg", "bdfaceg"):
                status, reply = srv.post("/v1/generate", {"prompt": prompt, "max_tokens": 12, "temperature": 0, "ignore_eos": True, "logprobs": True})
                assert status == 200 and len(reply["ids"]) == 12, reply
                out.append((reply["ids"], reply["logprobs"]))
            return out
        finally:
            srv.close()

    # A reply does not depend on where an expert's bytes come from: the host's tier gives the file's ids and log-probabilities, after a warm-up that put the slots back.
    # docs/TESTS.md says what the tiers of few frames hold.
    for slots, frames, starts in ((3, 2, 2), (3, 3, 1), (3, 4, 1), (3, 6, 1), (3, None, 2), (2, 10, 8)):
        alone = replies(["--cpu-moe"] + cached(slots) + ["--expert-host", "0"])
        for start in range(starts):
            kept = replies(["--cpu-moe"] + cached(slots) + ([] if frames is None else ["--expert-host", str(frames * moe.tier_frame(model))]))
            assert kept == alone, ("a server's replies with the host's tier differ from those without it", slots, frames, start, [a[0] == b[0] for a, b in zip(kept, alone)])
    served("homes", ["--cpu-moe", "--expert-profile", profile], 2, layers * n, pulled=0, covered=1.0)
    # One slot a layer holds the layer's most picked expert, too few of the profile's picks for the load to pass without its warning.
    share = sum(max(layer) for layer in counts) / sum(sum(layer) for layer in counts)
    assert share < 0.5, counts
    served("homes", ["--cpu-moe", "--expert-profile", profile] + cached(1), 2, layers, covered=share, warned=True)
    return modes + ["cache", "homes"]


def check_failed_read(directory):
    """A request whose missed experts cannot be read from the file fails, and once the file reads again every reply has the ids and log-probabilities of a server that never failed (docs/TESTS.md).
    On two devices also as a tensor group, whose members each read a pull that finds no frame, as most do here with two frames."""
    device = os.environ.get("LLMX_DEVICE", "cpu")
    if os.name == "nt" or not all(d.startswith(("vulkan", "rocm", "cuda")) for d in device.split(",")):
        return
    prompts = ("ab", "bcdefga", "gfedcba", "cdcdefef", "fagebdc", "dcbafeg")
    for name, config, group in [("one path", moe.CACHE_CONFIG, [])] + ([("a tensor group", moe.GROUP_CONFIG, ["--tensor-width", "2"])] if "," in device else []):
        model = os.path.join(directory, "failed-read-%d.gguf" % len(group))
        f32.write_model(model, moe.tensors(config=config), config=config, arch="qwen3moe")
        if common.device_lacks_expert_cache(model):
            print("server: SKIPPED the failed expert read, which needs an expert cache")
            return
        flags = group + ["--cpu-moe", "--expert-cache", str(2 * 3 * 3 * 64 * 16 * 4), "--expert-host", str(2 * moe.tier_frame(model))]
        body = lambda prompt: {"prompt": prompt, "max_tokens": 8, "temperature": 0, "ignore_eos": True, "logprobs": True}

        def ask(srv, prompt):
            status, reply = srv.post("/v1/generate", body(prompt))
            assert status == 200, (name, prompt, status, reply)
            return reply["ids"], reply["logprobs"]

        srv = Server(model, *flags)
        try:
            alone = {p: ask(srv, p) for p in prompts}
        finally:
            srv.close()
        first = min(t.offset for t in spec_decode.GGUF(model, lazy=True).tensors if "_exps." in t.name)
        with open(model, "rb") as file:
            file.seek(first)
            tail = file.read()
        srv = Server(model, *flags)
        try:
            assert ask(srv, prompts[0]) == alone[prompts[0]], name
            os.truncate(model, first)
            failed = [srv.post("/v1/generate", body(p))[0] for p in prompts[1:]]
            with open(model, "r+b") as file:
                file.seek(first)
                file.write(tail)
            assert any(s >= 500 for s in failed) and all(s in (200, 500) for s in failed), (name, failed)
            for p in prompts:
                assert ask(srv, p) == alone[p], (name, "a reply after a failed read differs", p)
        finally:
            srv.close()
        print("server: over %s %d of %d requests failed with the experts' file cut short, and every reply after it was whole again is the fault-free server's  [ok]" % (name, sum(s >= 500 for s in failed), len(failed)))


# The ids each prompt gets alone, then four at a time, where a pass holds one request's prompt rows beside another's decode rows.
# Ids rather than text: a synthetic model's greedy bytes need not be UTF-8.
def check_mixed(model, prompts, n, flags):
    srv = Server(model, *flags)
    try:
        alone = {}
        for p in prompts:
            status, reply = srv.post("/v1/generate", {"prompt": p, "max_tokens": n, "temperature": 0})
            assert status == 200, reply
            alone[p] = reply["ids"]
        for group in (prompts[:4], prompts[2:]):
            results = {}
            def worker(p):
                results[p] = srv.post("/v1/generate", {"prompt": p, "max_tokens": n, "temperature": 0})
            threads = [threading.Thread(target=worker, args=(p,)) for p in group]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for p in group:
                status, reply = results[p]
                assert status == 200 and reply["ids"] == alone[p], (p, reply, alone[p])
        return len(prompts)
    finally:
        srv.close()


def check_mxfp4(directory):
    """MXFP4 server replies against HF at the first token and against runs alone thereafter, without reuse or pauses."""
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_mxfp4.json"), encoding="utf-8") as f:
        goldens = json.load(f)
    assert [x["name"] for x in goldens["fixtures"]] == [x[0] for x in mxfp4.VARIANTS]
    worst = agreement = 0.0
    used_bounds = set()
    for (name, tied, routed), golden in zip(mxfp4.VARIANTS, goldens["fixtures"]):
        config, weights, packed = mxfp4.fixture(tied, routed)
        assert config == golden["config"] and mxfp4.weight_hash(weights) == golden["weights_sha256"]
        assert mxfp4.packed_hash(packed) == golden["packed_sha256"]
        model = mxfp4.write_fixture(os.path.join(directory, "server-mxfp4-" + name + ".gguf"), config, weights, packed, routed)
        if mxfp4.device_skip(model):
            print("server: SKIP MXFP4 - selected device has no MXFP4 kernel")
            return
        srv = Server(model)
        try:
            bodies, alone = [], []
            for case in golden["cases"]:
                body = dict(prompt=case["text"], max_tokens=3, temperature=0, ignore_eos=True, logprobs=True, top_logprobs=5)
                reply = post_ok(srv, "/v1/generate", body)
                scores = case["logits"]
                out, bounds = common.run_hf(["logits", model, case["text"], "--top", str(len(scores))])
                logits = dict(zip(*common.parse_logits(out)))
                common.hf_logit_error("server CLI " + name, logits, scores, bound=bounds["logit"])
                agreement = max(agreement, common.check_logprob_row(reply["top_logprobs"][0], logits))
                used_bounds.add(2 * bounds["logit"])
                top = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
                assert reply["ids"][0] == top[0], (name, case["text"], reply["ids"], top)
                observed = [entry["id"] for entry in reply["top_logprobs"][0]]
                assert common.top5_overlap(observed, top, [scores[i] for i in top], margin=2 * bounds["logit"]) == 5, (name, observed, top[:5])
                shift = max(scores)
                normalizer = math.log(math.fsum(math.exp(x - shift) for x in scores))
                for entry in reply["top_logprobs"][0]:
                    error = abs(entry["logprob"] - (scores[entry["id"]] - shift - normalizer))
                    assert error < 2 * bounds["logit"], (name, case["text"], entry, error)
                    worst = max(worst, error)
                assert len(reply["top_logprobs"][0]) == 5 and len(reply["ids"]) == 3, reply
                assert reply["logprobs"][0] == reply["top_logprobs"][0][0]["logprob"], reply
                bodies.append(body)
                alone.append(reply)
            results = {}
            barrier = threading.Barrier(len(bodies))
            def worker(i):
                barrier.wait(timeout=30)
                results[i] = srv.post("/v1/generate", bodies[i])
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(bodies))]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            for i, body in enumerate(bodies):
                status, reply = results[i]
                assert status == 200, reply
                for key in ("ids", "logprobs", "top_logprobs"):
                    assert reply[key] == alone[i][key], (name, i, key, reply, alone[i])
                events = srv.stream("/v1/generate", dict(body, stream=True))
                assert [e["id"] for e in events if e and "id" in e] == alone[i]["ids"]
                assert stream_logprobs("/v1/generate", events) == {k: alone[i][k] for k in ("logprobs", "top_logprobs")}
                assert events[-1] is None and events[-2].get("done") is True, events[-2:]
            health = srv.wait(lambda h: h["requests"]["now"]["active"] == 0, "MXFP4 request stayed active")
            assert health["reuse"]["since_start"]["forks"] == 0 and health["pressure"]["since_start"]["pauses"] == 0, health
        finally:
            srv.close()
    print("server: MXFP4 dense tied/untied and MoE, first-token HF logprobs (max error %.8f, witnessed bounds %s), "
          "server/CLI logprob error %.9f, concurrent and streamed replies exact, no donor hits or pauses  [ok]"
          % (worst, sorted(used_bounds), agreement))


def check_seeded(model):
    """Seeded requests on each of the sampler's four paths, four at a time and the other settings at their defaults, give the text `generate` gives alone with the same settings and seed, as the server writes it: the default top-k with its nucleus, the default top-k without one, a nucleus over the whole vocabulary, and every token kept."""
    cases = [({}, []), ({"top_k": 40, "top_p": 1.0}, ["--topk", "40", "--topp", "1"]),
             ({"top_k": 0, "top_p": 0.95}, ["--topk", "0", "--topp", "0.95"]),
             ({"top_k": 0, "top_p": 1.0}, ["--topk", "0", "--topp", "1"])]
    prompt, n, seed = "Once upon a time", 16, 7
    srv = Server(model)
    results = {}
    try:
        def worker(i):
            results[i] = srv.post("/v1/generate", dict({"prompt": prompt, "max_tokens": n, "seed": seed}, **cases[i][0]))
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(cases))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        srv.close()
    for i, (fields, sampling) in enumerate(cases):
        status, reply = results[i]
        assert status == 200, reply
        want = repaired(cli_reply(model, prompt, n, ["--seed", str(seed)] + sampling)[0])
        assert reply["text"] == want, (fields, reply["text"], want)


def check_stream_reuse(directory):
    """With the experts on the host and prompts of 100 tokens or more streamed, a 120-token prompt that forks a finished prompt's first block gives the ids and values it gives on a server of its own: its path follows the whole prompt, not the 56 tokens the fork leaves to read."""
    model = os.path.join(directory, "tiny-moe-192.gguf")
    f32.write_model(model, moe.tensors(), config=dict(moe.CONFIG, context_length=192), arch="qwen3moe")
    flags = ("--cpu-moe", "--moe-stream-from", "100")
    # 64 shared tokens, one block of the device's cache, then 56 of each prompt's own.
    shared = "".join(chr(ord("a") + i % 26) for i in range(64))
    tail = "".join(chr(ord("A") + i * 7 % 26) for i in range(56))
    first, second = shared + tail[::-1], shared + tail
    body = lambda p: {"prompt": p, "max_tokens": 8, "temperature": 0, "logprobs": True, "top_logprobs": TOP}
    srv = Server(model, *flags)
    try:
        status, alone = srv.post("/v1/generate", body(second))
        assert status == 200 and alone["reused_tokens"] == 0, alone
    finally:
        srv.close()
    srv = Server(model, *flags)
    try:
        for p in (first, second):
            status, reply = srv.post("/v1/generate", body(p))
            assert status == 200, reply
        assert reply["reused_tokens"] == 64, reply
        for key in ("ids", "logprobs", "top_logprobs"):
            assert reply[key] == alone[key], (key, reply[key], alone[key])
    finally:
        srv.close()


def check_limits(model):
    """The serving limits: a KV budget below the context bounds a request, and a full queue refuses with 503 rather than waiting, while the tokenize routes, which pass no queue, still answer and count a text past the budget."""
    srv = Server(model, "--max-seqs", "1", "--max-queue", "1", "--kv-tokens", "4096")
    held = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=60)
    queued = {}
    prompt = {"prompt": "The capital of France is", "temperature": 0}
    waiter = threading.Thread(target=lambda: queued.update(reply=srv.post("/v1/generate", dict(prompt, max_tokens=4))))
    try:
        long_text = " ".join(["the"] * 4200)
        long_ids = cli_tokenize(model, long_text)
        assert len(long_ids) > 4096, len(long_ids)
        assert srv.post("/v1/generate", {"prompt": long_text, "max_tokens": 1})[0] == 413
        # The one slot is held by a stream thousands of tokens long, which this check ends by leaving it, and the one queue place by the request after it.
        held.request("POST", "/v1/generate", json.dumps(dict(prompt, max_tokens=4000, ignore_eos=True, stream=True)), {"Content-Type": "application/json"})
        srv.wait(lambda h: h["requests"]["now"]["active"] == 1, "the held stream did not start", 60)
        waiter.start()
        full = srv.wait(lambda h: h["requests"]["now"]["queued"] == 1, "the second request did not queue", 60)
        status, refused = srv.post("/v1/generate", dict(prompt, max_tokens=4))
        assert status == 503 and refused["error"], (status, refused)
        tokenized = srv.post("/v1/tokenize", {"text": long_text})
        detokenized = srv.post("/v1/detokenize", {"tokens": long_ids})
        after = srv.get("/v1/health")
        assert full["requests"]["now"]["active"] == 1 and after["requests"]["now"]["active"] == 1 and after["requests"]["now"]["queued"] == 1, (full, after)
        assert tokenized == (200, {"tokens": long_ids, "count": len(long_ids)}), tokenized
        assert detokenized == (200, {"text": long_text}), detokenized
        held.close()
        waiter.join()
        assert queued["reply"][0] == 200, queued
    finally:
        held.close()
        srv.close()


def check_auth(model, directory):
    """Keys: a key file admits each of its keys and refuses a request without one or with a wrong one with 401 and a challenge, sent on the head alone, /v1/live stays open and health counts the refusals.
    A server without a key flag, with both or with a short key is refused as a usage error, and one with a missing key file as a missing file."""
    exe = common.exe_path()
    first, second = "first-key-0123456789", "second-key-abcdefghij"
    keys = os.path.join(directory, "keys.txt")
    with open(keys, "w", encoding="utf-8") as f:
        f.write("# the keys\n\n%s\n  %s  \n" % (first, second))

    def call(port, method, path, body=None, key=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        headers = {"Content-Type": "application/json"}
        if key is not None:
            headers["Authorization"] = "Bearer " + key
        conn.request(method, path, body=None if body is None else json.dumps(body).encode("utf-8"), headers=headers)
        r = conn.getresponse()
        raw = r.read()
        conn.close()
        return r.status, r.getheader("WWW-Authenticate"), json.loads(raw.decode("utf-8"))

    srv = Server(model, "--api-key-file", keys)
    try:
        assert call(srv.port, "GET", "/v1/live") == (200, None, {"status": "ok"})
        status, challenge, body = call(srv.port, "GET", "/v1/health")
        assert status == 401 and challenge == 'Bearer realm="llmx"' and "Bearer" in body["error"], (status, challenge, body)
        status, challenge, body = call(srv.port, "GET", "/v1/models", key="not-the-key-0123456789")
        assert status == 401 and challenge == 'Bearer realm="llmx", error="invalid_token"', (status, challenge, body)
        status, challenge, body = call(srv.port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "a"}]})
        assert status == 401 and body["error"]["type"] == "authentication_error" and body["error"]["code"] == "invalid_api_key", (status, body)
        for key in (first, second):
            status, challenge, body = call(srv.port, "POST", "/v1/generate", {"prompt": "a", "max_tokens": 2, "temperature": 0}, key=key)
            assert status == 200 and challenge is None and "text" in body, (status, body)
        # A request without a key is refused on its head: the 401 comes before the body it announces, which is never sent.
        s = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
        s.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 10000000\r\n\r\n")
        began = time.time()
        raw = b""
        while b"\r\n\r\n" not in raw:
            chunk = s.recv(4096)
            assert chunk, raw
            raw += chunk
        s.close()
        assert raw.startswith(b"HTTP/1.1 401") and time.time() - began < 5, raw[:80]
        # A request without a key whose body comes with its head in one write, as a client library sends it, up to a large image request: the 401 arrives, not a reset from a close with the body unread.
        for size in (1 << 20, 32 << 20):
            s = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
            raw, end = b"", "the end of the stream"
            began = time.monotonic()
            try:
                s.sendall(b"POST /v1/generate HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % size + b"x" * size)
                while True:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
            except ConnectionError as e:
                end = repr(e)
            took = time.monotonic() - began
            s.close()
            assert raw.startswith(b"HTTP/1.1 401") and end == "the end of the stream", (size, raw[:80], end, "after %.2f s" % took, srv.fate())
        status, challenge, health = call(srv.port, "GET", "/v1/health", key=first)
        assert status == 200 and health["requests"]["since_start"]["unauthorized"] == 6, (status, health["requests"]["since_start"])
    finally:
        srv.close()
    short = os.path.join(directory, "short.txt")
    with open(short, "w", encoding="utf-8") as f:
        f.write("short\n")
    for args, code, reason in (([], 2, "serve needs --api-key-file"), (["--api-key-file", short], 2, "at least 16 characters"),
                               (["--api-key-file", keys, "--no-auth"], 2, "set the same thing"),
                               (["--api-key-file", os.path.join(directory, "none.txt")], 1, "cannot open file: ")):
        p = subprocess.run([exe, "serve", model, "--port", "0"] + args, capture_output=True, timeout=60)
        err = p.stderr.decode("utf-8", "replace")
        assert p.returncode == code and reason in err, (args, p.returncode, err)


def check_json_bodies(model):
    """Under --no-auth a body must be application/json: text/plain, a form and no Content-Type are refused with 415 before the body is read, the type with a charset is taken, and a request without a body needs none."""
    srv = Server(model)
    try:
        body = json.dumps({"prompt": "a", "max_tokens": 2, "temperature": 0}).encode("utf-8")
        for content_type in ("text/plain", "application/x-www-form-urlencoded", None):
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=60)
            conn.putrequest("POST", "/v1/generate")
            if content_type:
                conn.putheader("Content-Type", content_type)
            conn.putheader("Content-Length", str(len(body)))
            conn.endheaders()
            conn.send(body)
            r = conn.getresponse()
            reply = json.loads(r.read().decode("utf-8"))
            conn.close()
            assert r.status == 415 and "application/json" in reply["error"], (content_type, r.status, reply)
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=60)
        conn.request("POST", "/v1/generate", body=body, headers={"Content-Type": "Application/JSON; charset=utf-8"})
        r = conn.getresponse()
        reply = json.loads(r.read().decode("utf-8"))
        conn.close()
        assert r.status == 200 and "text" in reply, (r.status, reply)
        assert srv.get("/v1/live") == {"status": "ok"}
    finally:
        srv.close()


def check_methods_and_stop(model):
    """A path the server has, asked with a method it does not take, is answered 405 with an Allow header naming the one it takes, in the path's error shape, while an unknown path stays 404; a stop that is not a text or an array of texts is refused with 400, and a null stop is absent."""
    srv = Server(model)
    try:
        compatible = ("/v1/chat/completions", "/v1/completions")
        for path, allowed in (("/v1/health", "GET"), ("/v1/live", "GET"), ("/v1/models", "GET"), ("/v1/tokenize", "POST"), ("/v1/detokenize", "POST"),
                              ("/v1/generate", "POST"), ("/v1/chat", "POST"), ("/v1/chat/completions", "POST"), ("/v1/completions", "POST")):
            method = "POST" if allowed == "GET" else "GET"
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=60)
            if method == "POST":
                conn.request(method, path, body=b"{}", headers={"Content-Type": "application/json"})
            else:
                conn.request(method, path)
            r = conn.getresponse()
            reply = json.loads(r.read().decode("utf-8"))
            conn.close()
            message = reply["error"]["message"] if path in compatible else reply["error"]
            assert r.status == 405 and r.getheader("Allow") == allowed and allowed in message, (path, method, r.status, r.getheader("Allow"), reply)
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=60)
        conn.request("GET", "/v1/nowhere")
        r = conn.getresponse()
        reply = json.loads(r.read().decode("utf-8"))
        conn.close()
        assert r.status == 404 and r.getheader("Allow") is None, (r.status, reply)
        for path in ("/v1/generate", "/v1/completions"):
            for stop in (5, True, {"a": "b"}, ["x", 3], [None]):
                status, err = srv.post(path, {"prompt": "a", "max_tokens": 2, "stop": stop})
                message = err["error"]["message"] if path in compatible else err["error"]
                assert status == 400 and "stop" in message, (path, stop, status, err)
            status, reply = srv.post(path, {"prompt": "a", "max_tokens": 2, "temperature": 0, "stop": None})
            assert status == 200, (path, status, reply)
    finally:
        srv.close()


def hold_places(port, places, held):
    """Fills `held` with silent connections until the server holds `places` of them and refuses one more with 503 in the native shape.
    The readiness poll read its reply by its length, so its place can still count here and one connection more is refused; each refused one is replaced until the newest alone is, within 10 s, before the server gives up a silent one."""
    deadline, refused = time.time() + 10, []
    while True:
        while len(held) <= places:
            held.append(socket.create_connection(("127.0.0.1", port), timeout=30))
        newest = held[-1]
        assert select.select(held, [], [], max(0, deadline - time.time()))[0], "no server of %d places: of %d connections the last round refused %d" % (places, places + 1, len(refused))
        # The server answers the refused in their order, so a second look also has those before the one that ended the wait.
        refused = select.select(held, [], [], 0)[0]
        for s in refused:
            data = b""
            while chunk := s.recv(4096):
                data += chunk
            head, _, raw = data.partition(b"\r\n\r\n")
            assert head.startswith(b"HTTP/1.1 503") and "connections" in json.loads(raw.decode("utf-8"))["error"], data[:300]
            held.remove(s)
            s.close()
        if refused == [newest]:
            return


def check_connection_cap(model):
    """Connections past what the server can serve, its seats and queue places and the reserve for the other routes, are answered 503 in their path's error shape and closed, but for the liveness probe, and the server serves again once they leave."""
    srv = Server(model, "--max-seqs", "1", "--max-queue", "1")
    held = []
    try:
        # The cap is the seat and the queue place plus the routes' reserve of 16 connections (server::connection_limit), each held open without a request.
        hold_places(srv.port, 18, held)
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
        conn.request("GET", "/v1/models")
        reply = conn.getresponse()
        body = json.loads(reply.read().decode("utf-8"))
        conn.close()
        assert reply.status == 503 and "connections" in body["error"], (reply.status, body)
        # The process is up however many wait, so what restarts a dead one is told so.
        assert srv.get("/v1/live") == {"status": "ok"}
        # The refusal reads the request line for a short while off the accept thread, so a compatible route's client gets its own error shape and a silent client the native one.
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
        conn.request("POST", "/v1/chat/completions", body=b"{}", headers={"Content-Type": "application/json"})
        reply = conn.getresponse()
        body = json.loads(reply.read().decode("utf-8"))
        conn.close()
        assert reply.status == 503 and isinstance(body.get("error"), dict) and "connections" in body["error"].get("message", ""), (reply.status, body)
        for s in held:
            s.close()
        held = []
        deadline = time.time() + 10
        while True:
            try:
                assert srv.get("/v1/models")["data"]
                break
            except urllib.error.HTTPError as e:
                assert e.code == 503 and time.time() < deadline, e.code
                time.sleep(0.1)
    finally:
        for s in held:
            s.close()
        srv.close()


def check_orderly_close(model):
    """A client that sends more than its request, a stray line end, a second request or a body longer than its Content-Length, and reads late gets the whole reply and then the end of the stream, not a reset, however its bytes arrive; clients that keep their side open after a reply take no other request's place."""
    srv = Server(model, "--max-seqs", "1", "--max-queue", "1")
    held = []
    try:
        text = "abcdefgh " * 20000
        status, want = srv.post("/v1/tokenize", {"text": text})
        assert status == 200 and want["count"] > 0, status
        data = json.dumps({"text": text}).encode()
        request = b"POST /v1/tokenize HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(data) + data
        short = b"GET /v1/live HTTP/1.1\r\nHost: x\r\n\r\n"
        cut = []
        # The long request's body is past the server's first read, so what follows it is still unread when the reply is written; what follows the short one comes with its head.
        for what, request, extra, want in [(name + " after " + kind, asked, extra, reply)
                                           for kind, asked, reply in (("a long request", request, want), ("a short request", short, {"status": "ok"}))
                                           for name, extra in (("a line end", b"\r\n"), ("a second request", short), ("a body too long", b"x" * 50000))]:
            # A small window and a late read leave the reply's end with the server when it closes.
            s = socket.socket()
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16384)
            s.settimeout(30)
            s.connect(("127.0.0.1", srv.port))
            s.sendall(request + extra)
            time.sleep(0.3)
            raw, end = b"", "the end of the stream"
            try:
                while True:
                    part = s.recv(65536)
                    if not part:
                        break
                    raw += part
            except ConnectionError as e:
                end = repr(e)
            s.close()
            head, _, body = raw.partition(b"\r\n\r\n")
            length = re.search(rb"(?i)content-length: (\d+)", head)
            if end != "the end of the stream" or not length or len(body) != int(length[1]) or not head.startswith(b"HTTP/1.1 200") or json.loads(body.decode("utf-8")) != want:
                cut.append("%s: %r, %d bytes of a reply of %s, then %s" % (what, head[:20], len(body), length and int(length[1]), end))
        assert not cut, cut
        # Twice the 18 places of this server (check_connection_cap), each client reading its reply to the end and staying.
        for i in range(36):
            s = socket.create_connection(("127.0.0.1", srv.port), timeout=30)
            held.append(s)
            s.sendall(b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n")
            raw = b""
            while True:
                part = s.recv(4096)
                if not part:
                    break
                raw += part
            assert raw.startswith(b"HTTP/1.1 200"), (i, raw[:200])
    finally:
        for s in held:
            s.close()
        srv.close()


def check_unencodable(directory):
    """A model whose vocabulary lacks the byte token `q`: /v1/tokenize refuses a text holding it with the 400 and the message the generating routes give, as a text and as messages, and `llmx tokenize` fails on it."""
    tokens = build_byte_vocab() + ["<|endoftext|>"]
    tokens[ord("q")] = "qq"
    model = f32.write_model(os.path.join(directory, "tiny-f32-no-q.gguf"), f32.tensors(True), tokens=tokens)
    p = common.run_process(["tokenize", model, "q"])
    assert p.returncode != 0 and b"not in vocab" in p.stderr, (p.returncode, p.stderr)
    srv = Server(model)
    try:
        messages = [{"role": "user", "content": "q"}]
        replies = [srv.post(path, body) for path, body in (("/v1/tokenize", {"text": "q"}),
                                                           ("/v1/generate", {"prompt": "q", "max_tokens": 1}),
                                                           ("/v1/tokenize", {"messages": messages}),
                                                           ("/v1/chat", {"messages": messages, "max_tokens": 1}))]
        assert all(status == 400 for status, _ in replies) and len({err["error"] for _, err in replies}) == 1, replies
    finally:
        srv.close()


def same_choice(alone, got, what):
    """A compatible reply's choice against the same request's alone: its text, its finish and every token's values, the first differing token named."""
    a, b = alone["logprobs"], got["logprobs"]
    first = next((i for i, pair in enumerate(zip(zip(a["tokens"], a["token_logprobs"], a["top_logprobs"]),
                                                 zip(b["tokens"], b["token_logprobs"], b["top_logprobs"]))) if pair[0] != pair[1]), None)
    assert first is None and got == alone, "%s: token %s of %d differs from the request alone" % (what, first, len(a["tokens"]))


def check_uncapped(model):
    """Uncapped requests share a small pool: each reserves its prompt and grows, a request is paused when the pool runs out and resumes from its history, and every one runs to its own end with the tokens and log-probabilities it gives alone, where it never pauses."""
    srv = Server(model, "--max-seqs", "4", "--kv-tokens", "1024")
    try:
        prompts = ["The capital of France is", "Once upon a time", "def fib(n):"]
        body = lambda p: {"prompt": p, "temperature": 0, "logprobs": TOP}
        alone = {}
        began = time.time()
        for p in prompts:
            status, reply = srv.post("/v1/completions", body(p), timeout=600)
            assert status == 200, reply
            alone[p] = reply["choices"][0]
        # The group runs the three replies in turns through a pool that holds about one, and a resume can recompute a history up to 1.5 times its reply, so it is bounded by the alone time measured on this host.
        timeout = max(600, 4 * (time.time() - began))
        before = srv.get("/v1/health")
        results = {}
        failure = []
        def worker(p):
            try:
                results[p] = srv.post("/v1/completions", body(p), timeout=timeout)
            except Exception as e:
                failure.append((p, e))
        threads = [threading.Thread(target=worker, args=(p,)) for p in prompts]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not failure, ("an uncapped request beside others failed within %.0f seconds, four times the alone replies'" % timeout, failure)
        for p in prompts:
            status, reply = results[p]
            assert status == 200 and reply["choices"][0]["finish_reason"] in ("stop", "length"), (p, reply)
            assert reply["usage"]["total_tokens"] <= 1024, (p, reply)
            same_choice(alone[p], reply["choices"][0], "an uncapped request paused beside others, %r" % p)
        health = srv.get("/v1/health")
        assert health["requests"]["now"]["active"] == 0 and health["requests"]["now"]["queued"] == 0 and health["requests"]["now"]["paused"] == 0, health
        assert health["pressure"]["since_start"]["pauses"] > before["pressure"]["since_start"]["pauses"], (before, health)
        # Resumes take device donors back, promote host donors or recompute missing rows; count only this concurrent group.
        resumed = lambda h: (h["pressure"]["since_start"]["recomputed_tokens"], h["pressure"]["since_start"]["resumes_taking_history_back"], h["reuse"]["host"]["since_start"]["promotions"])
        assert any(x > y for x, y in zip(resumed(health), resumed(before))), (before, health)
    finally:
        srv.close()


def check_paused_prefill(model):
    """A long uncapped prompt read one token a pass is still prefilling when an earlier uncapped request has to grow and the pool has no room, so it is paused part-way; resumed, its greedy text is the CLI's for the whole prompt and its values those it gives alone."""
    flags = ("--ubatch", "1")
    # A 551-token prompt in a pool of 1280: with 64- or 128-token blocks, both initial prompt+256 reservations fit; the short request's next 256-token growth does not.
    with open(os.path.join(os.path.dirname(__file__), "data", "wiki.test.raw"), encoding="utf-8") as f:
        long_prompt = f.read()[:2170]
    # A stop string ends the long request a few tokens in, enough to tell which prompt it resumed from.
    body = {"prompt": long_prompt, "temperature": 0, "stop": [" ."], "logprobs": TOP}
    # Alone on a server of its own, so no donor of this run's is there for the paused request to fork.
    srv = Server(model, "--kv-tokens", "1280", *flags)
    try:
        status, alone = srv.post("/v1/completions", body, timeout=900)
        assert status == 200, alone
    finally:
        srv.close()
    # The long request must arrive between the witness and the short one's growth, which a host starved under load can miss (issue 1155).
    # A miss, the long reply ending with no pause seen part-way, runs the scenario again on a fresh server.
    misses = []
    for _ in range(3):
        missed = paused_prefill_attempt(model, flags, body, long_prompt, alone)
        if missed is None:
            return
        misses.append(missed)
    raise AssertionError(("long prompt was not paused part-way through prefill in 3 attempts", misses))


def paused_prefill_attempt(model, flags, body, long_prompt, alone):
    """One run of check_paused_prefill's scenario on a fresh server: None once its checks pass, or the health at the end of a run whose long request finished without a pause part-way through prefill."""
    srv = Server(model, "--kv-tokens", "1280", *flags)
    s = None
    drainer = None
    later = None
    try:
        # Tokenize both prompts before streaming; the long request then has the whole of the short one's first reservation, over 300 tokens, to arrive in, and more prompt than that to read.
        short_prompt = "Once upon a time"
        short_tokens = len(cli_tokenize(model, short_prompt))
        long_tokens = len(cli_tokenize(model, long_prompt))
        s = srv.open("/v1/completions", {"prompt": short_prompt, "temperature": 0, "stream": True, "ignore_eos": True})
        def drain_stream():
            try:
                while s.recv(65536):
                    pass
            except OSError:
                pass
        drainer = threading.Thread(target=drain_stream)
        drainer.start()
        deadline = time.time() + 900
        while True:
            health = srv.get("/v1/health")
            short = next((item for item in health["requests"]["live"]["items"]
                          if item["prompt_tokens"] == short_tokens), None)
            if short and short["phase"] == "generate" and short["published_tokens"]:
                break
            assert time.time() < deadline, ("short request did not start its reply", health)
            time.sleep(0.05)

        result = []
        failure = []
        def worker():
            try:
                result.append(srv.post("/v1/completions", body, timeout=900))
            except Exception as e:
                failure.append(e)
        later = threading.Thread(target=worker)
        later.start()
        # Observe the long request paused before it finishes prefill, not just a pool pause elsewhere in the run.
        deadline = time.time() + 900
        paused_prefill = None
        while later.is_alive():
            health = srv.get("/v1/health")
            long_live = next((item for item in health["requests"]["live"]["items"]
                              if item["prompt_tokens"] == long_tokens), None)
            if long_live and long_live["phase"] == "paused" and 0 < long_live["prefilled_tokens"] < long_tokens:
                paused_prefill = (health, long_live)
                break
            assert time.time() < deadline, ("long prompt was not paused part-way through prefill", health)
            time.sleep(0.05)
        if paused_prefill is None:
            # Only a long reply that succeeded counts as a miss; a failed one fails the check.
            later.join(timeout=30)
            if failure:
                raise failure[0]
            assert result and result[0][0] == 200, result
            return srv.get("/v1/health")
        try:
            s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        s.close()
        drainer.join(timeout=30)
        assert not drainer.is_alive(), "short stream reader did not stop after the client closed"
        later.join(timeout=900)
        assert not later.is_alive(), "long request did not finish within its 900-second timeout"
        # A post that failed in the worker raises its own error here rather than leaving result empty.
        if failure:
            raise failure[0]
        status, reply = result[0]
        assert status == 200, reply
        want = cli_greedy_text(model, long_prompt, reply["usage"]["completion_tokens"], flags)
        # The stop text ends the reply and is left out of the compatible route's text, so the CLI's text is the reply's and the stop text, which the token completing it may be followed by.
        text = reply["choices"][0]["text"]
        assert reply["choices"][0]["finish_reason"] == "stop" and " ." not in text and want.startswith(text + " ."), (text, want)
        same_choice(alone["choices"][0], reply["choices"][0], "a prompt paused while prefilling")
        health = srv.get("/v1/health")
        assert health["requests"]["now"]["active"] == 0 and health["pressure"]["since_start"]["pauses"] >= 1, health
    finally:
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            s.close()
        srv.close()
        if drainer is not None:
            drainer.join(timeout=30)
            assert not drainer.is_alive(), "short stream reader remained blocked after server shutdown"
        if later is not None:
            later.join(timeout=30)
            assert not later.is_alive(), "long request worker remained blocked after server shutdown"


def check_conversation(model, text):
    """A conversation whose history grows past half of a small pool: each follow-up repeats the last turn's prompt and reply and adds half of `text`, and forks the last turn's prompt however full the pool is but never its reply, whose rows decode computed, so its `reused_tokens` stays within the last turn's prompt and, once the last turn's prompt passes 512 tokens, where a device's tile takes one split whatever the length, grows with the server's `prefix_tokens` on every follow-up, and it gives the CLI's greedy text for its whole prompt."""
    pool, n, turns = 1024, 16, 6
    srv = Server(model, "--kv-tokens", str(pool))
    try:
        words = text.split(" ")
        halves = [" ".join(words[:len(words) // 2]), " ".join(words[len(words) // 2:])]
        prompt, reused, prefix, last = halves[0], 0, 0, 0
        for turn in range(turns):
            status, reply = srv.post("/v1/generate", {"prompt": prompt, "max_tokens": n, "temperature": 0})
            assert status == 200, reply
            assert reply["text"] == cli_greedy_text(model, prompt, n), (turn, reply["text"])
            health = srv.get("/v1/health")
            if turn:
                assert reply["reused_tokens"] <= last, (turn, reply["reused_tokens"], last)
            if last >= 512:
                assert reply["reused_tokens"] > reused and health["reuse"]["since_start"]["tokens"] > prefix, (turn, reply["prompt_tokens"], reply["reused_tokens"], reused, health)
            reused, prefix, last = reply["reused_tokens"], health["reuse"]["since_start"]["tokens"], reply["prompt_tokens"]
            prompt += reply["text"] + " " + halves[(turn + 1) % 2]
        assert reply["prompt_tokens"] > pool // 2, reply
        return turns
    finally:
        srv.close()


def check_unrelated_donor(model):
    """A follow-up turn beside an unrelated donor, on a pool with room for the follow-up once the turn it repeats is consumed but not beside both donors: the follow-up consumes that turn's history rather than evicting the unrelated donor, so a later prompt repeating the unrelated request's history still reuses it, with the CLI's greedy text."""
    pool, n = 1344, 16
    srv = Server(model, "--kv-tokens", str(pool))
    try:
        with open(os.path.join(os.path.dirname(__file__), "data", "wiki.test.raw"), encoding="utf-8") as f:
            text = f.read()
        # Every prompt passes 449 tokens, so on a device each takes the tile split the others do and a fork may take its rows.
        # The unrelated request keeps 495 tokens and the first turn 528, and the follow-up's about 805 (512 shared with the first turn) fits beside one of them but not both: 11 blocks of 128 and 21 of 64 against 12 and 22.
        unrelated, first = text[4000:6000], text[:2000]
        replies = []
        for prompt in (unrelated, first):
            status, reply = srv.post("/v1/generate", {"prompt": prompt, "max_tokens": n, "temperature": 0})
            assert status == 200 and reply["reused_tokens"] == 0, reply
            replies.append(reply)
        status, reply = srv.post("/v1/generate", {"prompt": first + replies[1]["text"] + " " + text[2000:3100], "max_tokens": n, "temperature": 0})
        assert status == 200 and reply["reused_tokens"] > 0, reply
        # One donor went to make room for the follow-up, so the pool was short; the first turn's is the one it consumed.
        health = srv.get("/v1/health")
        assert health["reuse"]["device"]["now"]["entries"] == 2, health
        later = unrelated + replies[0]["text"] + " " + text[6000:6200]
        status, reply = srv.post("/v1/generate", {"prompt": later, "max_tokens": n, "temperature": 0})
        assert status == 200 and reply["reused_tokens"] > 0, (reply, srv.get("/v1/health"))
        assert reply["text"] == cli_greedy_text(model, later, n), (reply["text"],)
    finally:
        srv.close()


def check_job_wait_said_once(model):
    """A read-ahead job that waits for spare room says so once until it starts (production, 2026-10-17): a conversation's donor fills the pool beside a second conversation's 600-token reply, whose job would take that donor's room, so it waits while the reply grows.
    Each growth of its ids replaces the waiting job, every 32 generated tokens, and the line must not come again with each; returns the times the server said it."""
    with open(os.path.join(os.path.dirname(__file__), "data", "wiki.test.raw"), encoding="utf-8") as f:
        text = f.read()

    def body(i):
        return {"messages": [{"role": "user", "content": text[i * 3000:i * 3000 + 2000] + "\n\nSummarize this."}], "max_tokens": 600, "temperature": 0,
                "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}

    srv = Server(model, "--kv-tokens", "2304", "--max-seqs", "4")
    try:
        post_ok(srv, "/v1/chat/completions", body(0))
        srv.wait(lambda h: h["reread"]["now"]["jobs"] == 0 and h["reread"]["since_start"]["jobs"] >= 1, "the first reply was not read again", 60)
        post_ok(srv, "/v1/chat/completions", body(1))
        said = [line for line in srv.log_lines() if "waits for spare room" in line]
    finally:
        srv.close()
    assert len(said) == 1, said
    return len(said)


def check_reprefill(model):
    """A chat reply read again as prompt rows (docs/SPECULATIVE.md, section 2, Idle re-prefill): after a first turn of about 500 tokens and a 160-token reply without reasoning, the server reads what the next turn begins with while idle, so a follow-up turn on /v1/chat/completions reuses tokens past the first turn's prompt, into its reply, and gives the reply the same request gives on a fresh server; returns the tokens it reused and the first turn's prompt."""
    with open(os.path.join(os.path.dirname(__file__), "data", "wiki.test.raw"), encoding="utf-8") as f:
        text = f.read()[:2000]
    first = {"messages": [{"role": "user", "content": text + "\n\nSummarize this."}], "max_tokens": 160, "temperature": 0,
             "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}}
    srv = Server(model)
    try:
        a = post_ok(srv, "/v1/chat/completions", first)
        srv.wait(lambda h: h["reread"]["since_start"]["jobs"] >= 1, "the first turn's reply was not read again", 60)
        messages = first["messages"] + [{"role": "assistant", "content": a["choices"][0]["message"]["content"]}, {"role": "user", "content": "Shorter."}]
        follow = dict(first, messages=messages, max_tokens=32)
        b = post_ok(srv, "/v1/chat/completions", follow)
        reused, prompt = b["timings"]["cache_n"], a["usage"]["prompt_tokens"]
        assert reused > prompt, (reused, prompt, srv.get("/v1/health"))
    finally:
        srv.close()
    fresh = Server(model)
    try:
        c = post_ok(fresh, "/v1/chat/completions", follow)
        assert c["timings"]["cache_n"] == 0, c
    finally:
        fresh.close()
    assert b["choices"][0]["message"] == c["choices"][0]["message"], (b["choices"][0], c["choices"][0])
    return reused, prompt


def check_reprefill_reasoning(model):
    """A follow-up that sends the reply's reasoning back as reasoning_content, as the chat companion does, under the Qwen 3.8 template, which renders every earlier turn's reasoning: the reply is read again with its reasoning, so the follow-up reuses tokens past the first turn's prompt (docs/SPECULATIVE.md, section 2, Idle re-prefill).
    Production on 2026-11-22 read the reply again without its reasoning, and a 29000-token follow-up reused nothing; returns the tokens reused and the first turn's prompt."""
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_chat_template.json"), encoding="utf-8") as f:
        template = next(t["template"] for t in json.load(f)["templates"] if t["name"] == "Qwen3.8")
    with open(os.path.join(os.path.dirname(__file__), "data", "wiki.test.raw"), encoding="utf-8") as f:
        text = f.read()[:2000]
    first = {"messages": [{"role": "user", "content": text + "\n\nSummarize this."}], "max_tokens": 160, "temperature": 0, "ignore_eos": True}
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "qwen38.jinja")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(template)
        srv = Server(model, "--chat-template-file", path)
        try:
            a = post_ok(srv, "/v1/chat/completions", first)
            reply = a["choices"][0]["message"]
            assert reply.get("reasoning_content"), reply
            srv.wait(lambda h: h["reread"]["since_start"]["jobs"] >= 1, "the first turn's reply was not read again", 60)
            back = {"role": "assistant", "content": reply["content"], "reasoning_content": reply["reasoning_content"]}
            b = post_ok(srv, "/v1/chat/completions", dict(first, messages=first["messages"] + [back, {"role": "user", "content": "Shorter."}], max_tokens=8))
            reused, prompt = b["timings"]["cache_n"], a["usage"]["prompt_tokens"]
            assert reused > prompt, (reused, prompt, srv.get("/v1/health"))
        finally:
            srv.close()
    return reused, prompt


def check_host_tier(model):
    """Donors kept in host memory (docs/SPECULATIVE.md, section 2, Host tier): two conversations of about 500 tokens alternate on a 1024-token pool that holds one finished turn beside the next request, so each turn evicts the other conversation's donor; with the host tier each follow-up promotes its own and reuses its prefix, with the CLI's greedy text, and without it reuses nothing. Returns the tokens the follow-ups reused."""
    with open(os.path.join(os.path.dirname(__file__), "data", "wiki.test.raw"), encoding="utf-8") as f:
        text = f.read()
    n = 16
    reused = {}
    for host in ("1073741824", "0"):
        srv = Server(model, "--kv-tokens", "1024", "--host-cache-bytes", host)
        try:
            first = {}
            for key, part in (("a", text[:2000]), ("b", text[4000:6000])):
                first[key] = part + post_ok(srv, "/v1/generate", {"prompt": part, "max_tokens": n, "temperature": 0})["text"]
            total = 0
            for key, more in (("a", text[2000:2400]), ("b", text[6000:6400])):
                prompt = first[key] + " " + more
                reply = post_ok(srv, "/v1/generate", {"prompt": prompt, "max_tokens": n, "temperature": 0})
                assert reply["text"] == cli_greedy_text(model, prompt, n), (host, key, reply["text"])
                total += reply["reused_tokens"]
            health = srv.get("/v1/health")
            if host != "0":
                assert total > 0 and health["reuse"]["host"]["since_start"]["promotions"] >= 2 and health["reuse"]["host"]["since_start"]["bytes_moved"] > 0, (total, health)
            else:
                assert total == 0 and health["reuse"]["host"]["now"]["entries"] == 0, (total, health)
            reused[host] = total
        finally:
            srv.close()
    return reused["1073741824"]


def disk_flags(root, *extra, host=64 << 20, disk=256 << 20):
    """A disk tier of `disk` bytes in `root` under a host tier of `host`, keeping no floor, small enough for any runner; the CPU holds no host tier unless one is given."""
    return ("--host-cache-bytes", str(host), "--disk-cache-bytes", str(disk), "--disk-cache-dir", root, "--disk-cache-floor", "0") + tuple(extra)


def servers_in(root):
    return sorted(d for d in os.listdir(root) if d.startswith("server-"))


# How long a check waits for what stands behind a flush of the disk tier's files, as `kDiskWait` in tests/waits.hpp: a busy pool took 14 to 40 s for each.
DISK_WAIT = 300


def terminate(srv, seconds=DISK_WAIT):
    """SIGTERM, then the exit status once the server has exited cleanly within `seconds`."""
    srv.proc.send_signal(signal.SIGTERM)
    status = srv.proc.wait(timeout=seconds)
    srv.log.close()
    return status


def disk_identity_text(model, cache, *flags):
    """The identity text a server of `model` with a disk tier in `cache` writes beside its entries."""
    srv = Server(model, *(disk_flags(cache) + flags))
    try:
        deadline = time.time() + DISK_WAIT
        found = []
        while not found and time.time() < deadline:
            found = [os.path.join(cache, d, "identity") for d in (servers_in(cache) if os.path.isdir(cache) else [])
                     if os.path.isfile(os.path.join(cache, d, "identity")) and os.path.getsize(os.path.join(cache, d, "identity"))]
            time.sleep(0.05)
        assert found, "the server wrote no identity beside its entries"
        return open(found[0], encoding="utf-8").read()
    finally:
        srv.close()


def check_rope(model, directory):
    """The rope a server runs (docs/CLI.md, Rope scaling) on the synthetic model of a 16-token context: /v1/health's rope without --yarn and with --yarn 2, which doubles the context, a forced greedy reply equal to generate with the same flag, logits unlike the unscaled rope's with the record and its warning on stderr, and the disk tier's identity keyed on the rope, a line for YaRN only and another factor another identity."""
    srv = Server(model)
    try:
        assert srv.get("/v1/health")["rope"] == {"type": "none", "context": 16, "forced": False, "declared": {"type": "none"}, "requested": None}, srv.get("/v1/health")["rope"]
    finally:
        srv.close()
    flags = ("--yarn", "2")
    srv = Server(model, *flags)
    try:
        health = srv.get("/v1/health")
        rope = health["rope"]
        assert health["server"]["context_tokens"] == 32, health["server"]
        assert rope == {"type": "yarn", "factor": 2, "original": 16, "attention_factor": rope["attention_factor"], "beta_fast": 32, "beta_slow": 1, "context": 32,
                        "forced": True, "declared": {"type": "none"}, "requested": {"factor": 2, "original": None}}, rope
        assert abs(rope["attention_factor"] - (0.1 * math.log(2) + 1)) < 1e-6, rope
        reply = post_ok(srv, "/v1/generate", {"prompt": "abc", "max_tokens": 20, "temperature": 0})
        want, count = cli_reply(model, "abc", 20, flags + ("--temp", "0"))
        assert reply["text"] == repaired(want) and len(reply["ids"]) == count, (reply, want)
    finally:
        srv.close()
    p = common.run_process(["logits", model, "abcdefgh", "--yarn", "2"], cache="f32", text=True)
    q = common.run_process(["logits", model, "abcdefgh"], cache="f32", text=True)
    assert p.returncode == 0 and q.returncode == 0 and p.stdout != q.stdout, "logits under --yarn 2 are those of the unscaled rope"
    assert "rope: yarn factor 2 over 16 -> context 32" in p.stderr and "warning: YaRN forced" in p.stderr and "rope:" not in q.stderr, p.stderr
    texts = [disk_identity_text(model, os.path.join(directory, "rope-%d" % k), *f) for k, f in enumerate(((), ("--yarn", "2"), ("--yarn", "3")))]
    assert "rope " not in texts[0] and "rope yarn factor 2 original 16" in texts[1] and "rope yarn factor 3 original 16" in texts[2], texts
    assert len(set(texts)) == 3, "two ropes share a disk identity"


def check_disk_identity(directory):
    """The disk tier's identity covers every file of a sharded model (docs/design/DISK-TIER.md, The entry file): two models of three shards whose first shard, metadata alone, is the same bytes and whose tensors differ must not share an identity, or the entries one kept would be adopted for the other.
    Each is served with a disk tier of its own, and the identity text its server writes beside its entries is read: the two differ, and each names the digest of every one of its files."""
    import hashlib
    texts, digests = [], []
    for seed in (12345, 12346):
        root = os.path.join(directory, "identity-%d" % seed)
        os.makedirs(root)
        model = f32.write_model(os.path.join(root, "model.gguf"), f32.tensors(False, seed), shards=3)
        files = sorted(f for f in os.listdir(root) if f.endswith(".gguf"))
        assert len(files) == 3 and os.path.join(root, files[0]) == model, (model, files)
        digests.append([hashlib.sha256(open(os.path.join(root, f), "rb").read()).hexdigest() for f in files])
        texts.append(disk_identity_text(model, os.path.join(root, "cache")))
    assert digests[0][0] == digests[1][0] and digests[0][1:] != digests[1][1:], "the two models' first shards differ, or their tensors do not"
    assert texts[0] != texts[1], "two models that share a first shard and differ in their tensors have one disk identity:\n" + texts[0]
    for text, ds in zip(texts, digests):
        assert all(d in text for d in ds), (text, ds)


def starting_health(port):
    """/v1/health while the server starts: its status code and its parsed body, or None while nothing listens."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/v1/health" % port, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))
    except OSError:
        return None


def assert_fresh(health):
    """A server that has served nothing yet: every number under a `since_start` key of /v1/health is 0, no request is live or was sampled live, and no stage has a recent pass or a price (docs/SERVER.md, Warm-up).
    The time the driver kept a ROCm card's queues stopped is the driver's count, so its form alone is held and a time above 0 is printed (docs/SERVER.md, Queues the driver stops).
    The system's memory moves it while the server loads, and so do llmx's own requests for large pages, which this check does not hold (issue 3903)."""
    def zero(v):
        if isinstance(v, dict):
            return all(zero(x) for x in v.values())
        if isinstance(v, list):
            return all(zero(x) for x in v)
        return isinstance(v, str) or v is None or v == 0

    def counted(v, path):
        if isinstance(v, dict):
            for key, x in v.items():
                if key == "since_start" and not zero(x):
                    yield "%s.since_start %s" % (path, json.dumps(x))
                else:
                    yield from counted(x, "%s.%s" % (path, key))
        elif isinstance(v, list):
            for i, x in enumerate(v):
                yield from counted(x, "%s[%d]" % (path, i))

    held = health["held_queues"]
    assert list(held) == ["since_start"] and all(list(d) == ["device", "ms"] and d["device"].startswith("rocm:") and type(d["ms"]) is int and d["ms"] >= 0 for d in held["since_start"]), held
    for d in held["since_start"]:
        if d["ms"] > 0:
            print("server: the driver stopped the queues of %s for %d ms before the first request, which is no error here (docs/SERVER.md, Queues the driver stops)" % (d["device"], d["ms"]))
    found = list(counted({key: v for key, v in health.items() if key != "held_queues"}, "health"))
    assert not found, found
    live = health["requests"]["live"]
    assert live["total"] == 0 and live["items"] == [] and live["sample_elapsed_ms"] == 0 and zero(live["work"]), live
    service = health["service"]
    for stage in service["stages"]:
        assert stage["recent"] == [] and stage["prices"] == {"decode": [], "chunks": [], "rides": []}, stage
    assert all(q["count"] == 0 for q in service["requests"].values()), service["requests"]


def check_fresh_rule():
    """`assert_fresh` on planted healths: the time the driver stopped a ROCm card's queues is no count of the server's and may stand at any value, one line telling of it, and every other number must be 0."""
    def fresh(held, passes=0):
        said = io.StringIO()
        try:
            with contextlib.redirect_stdout(said):
                assert_fresh({"held_queues": held, "passes": {"since_start": {"fed": passes}}, "service": {"stages": [], "requests": {"queued": {"count": 0}}},
                              "requests": {"since_start": {"finished": 0}, "live": {"total": 0, "items": [], "sample_elapsed_ms": 0, "work": {"prefilled_tokens": 0}}}})
        except AssertionError:
            return None
        return said.getvalue()

    def stopped(device, ms):
        return {"since_start": [{"device": device, "ms": ms}]}
    told = "server: the driver stopped the queues of rocm:0 for 16 ms before the first request, which is no error here (docs/SERVER.md, Queues the driver stops)\n"
    for what, got, want in (("no card says", fresh({"since_start": []}), ""),
                            ("a card not stopped", fresh(stopped("rocm:0", 0)), ""),
                            ("a card stopped for 16 ms", fresh(stopped("rocm:0", 16)), told),
                            ("a pass counted", fresh({"since_start": []}, 1), None),
                            ("a pass counted beside a stopped card", fresh(stopped("rocm:0", 16), 1), None),
                            ("a stop on a device whose driver tells none", fresh(stopped("vulkan:0", 16)), None),
                            ("a time below 0", fresh(stopped("rocm:0", -1)), None),
                            ("a time that is no whole number", fresh(stopped("rocm:0", "16")), None),
                            ("another field beside the time", fresh({"since_start": [{"device": "rocm:0", "ms": 16, "stops": 1}]}), None),
                            ("another number beside the list", fresh({"since_start": [], "now": 1}), None)):
        assert (got is None) == (want is None), "planted health, %s: %s, expected %s" % (what, "not fresh" if got is None else "fresh", "not fresh" if want is None else "fresh")
        assert got == want, "planted health, %s: it prints %r, expected %r" % (what, got, want)


def own_process_space():
    """The command before another that makes it process 1 of a namespace of its own, as in a container, or [] where the machine gives none."""
    if sys.platform != "linux" or not shutil.which("unshare"):
        return []
    # Root needs no user namespace, which some machines refuse.
    for user in ([], ["--user", "--map-root-user"]):
        space = ["unshare"] + user + ["--pid", "--fork", "--kill-child"]
        if subprocess.run(space + ["true"], capture_output=True).returncode == 0:
            return space
    return []


def signal_first(proc, sig):
    """Sends `sig` to the process 1 that a command of own_process_space started, which waits for it."""
    with open("/proc/%d/task/%d/children" % (proc.pid, proc.pid)) as f:
        os.kill(int(f.read().split()[0]), sig)


def check_startup(model, directory, space):
    """The server listens before it loads (docs/SERVER.md, Startup): with a model whose path is a pipe nothing writes yet, its load waits in reading the metadata, and /v1/health answers 503 with the start's record, the devices done and the metadata running, the server's and the requests' objects in their shapes, /v1/live answers 200, and every other route answers 503 in its clients' shape.
    SIGTERM then ends it within seconds and nothing listens on its port; a pipe given bytes that are no model ends the load, and the server exits nonzero with the error.
    A server that loads its model keeps the record once it serves: every phase in its load mode's order done, the weights' bytes all read and each file streamed named, and the phase ready."""
    if sys.platform == "win32":
        return False
    for ending in ("signal", "fault") + (("SIGTERM to process 1", "SIGINT to process 1") if space else ()):
        pipe = os.path.join(directory, "startup-%s.gguf" % ending.replace(" ", "-"))
        os.mkfifo(pipe)
        log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        first = ending.endswith("process 1")
        proc = subprocess.Popen((space if first else []) + [common.exe_path()] + common.device_args(["serve", pipe, "--no-auth"], "f32") + ["--host", "127.0.0.1", "--port", "0"],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 60
            got = port = None
            while got is None or got[1]["startup"]["phase"] != "metadata":
                assert proc.poll() is None and time.time() < deadline, "a server whose model is a pipe did not answer while it read the metadata: %s" % (got,)
                if port is None:
                    # The server writes through this very opening, so it is read without moving where the next line lands.
                    port = common.announced_port(os.pread(log.fileno(), 65536, 0).decode("utf-8", "replace"))
                got = starting_health(port) if port else None
                time.sleep(0.05)
            status, health = got
            assert status == 503 and health["status"] == "starting", got
            assert set(health) == {"status", "server", "requests", "startup"}, health
            assert {"version", "numerics", "uptime_s", "model"} <= set(health["server"]) and health["requests"]["now"]["active"] == 0, health
            startup = health["startup"]
            assert [p["name"] for p in startup["phases"]] == ["devices", "metadata"], startup
            assert [p["state"] for p in startup["phases"]] == ["done", "running"] and startup["elapsed_s"] >= 0 and startup["started_unix"] > 0, startup
            with urllib.request.urlopen("http://127.0.0.1:%d/v1/live" % port, timeout=10) as r:
                assert r.status == 200 and json.loads(r.read().decode("utf-8")) == {"status": "ok"}, "liveness did not answer while the server starts"
            native = urllib.request.Request("http://127.0.0.1:%d/v1/generate" % port, data=b'{"text":"a"}', headers={"Content-Type": "application/json"})
            compat = urllib.request.Request("http://127.0.0.1:%d/v1/completions" % port, data=b'{"prompt":"a"}', headers={"Content-Type": "application/json"})
            for req, shape in ((native, str), (compat, dict)):
                try:
                    urllib.request.urlopen(req, timeout=10)
                    raise AssertionError("a route answered while the server starts")
                except urllib.error.HTTPError as e:
                    body = json.loads(e.read().decode("utf-8"))
                    assert e.code == 503 and isinstance(body["error"], shape), (e.code, body)
            if ending == "signal":
                began = time.time()
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=10)
                assert time.time() - began < 10 and proc.returncode != 0, proc.returncode
                assert starting_health(port) is None, "a server stopped while it starts still listens"
            elif first:
                sig = getattr(signal, ending.split()[0])
                signal_first(proc, sig)
                try:
                    status = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    raise AssertionError("a %s does nothing while the server starts" % ending)
                assert status == 128 + sig, (ending, status)
            else:
                # The server may close its end once the first bytes show no model, before the write is flushed (macOS), which is no failure of the check.
                try:
                    with open(pipe, "wb") as f:
                        f.write(b"no model at all")
                except BrokenPipeError:
                    pass
                status = proc.wait(timeout=60)
                log.seek(0)
                text = log.read()
                assert status != 0 and "serving" not in text and text.strip(), (status, text)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.close()
    srv = Server(model)
    try:
        startup = srv.get("/v1/health")["startup"]
        names = [p["name"] for p in startup["phases"]]
        # A mapped load warms its weights before the fit, since the model adopts each weight as it resolves it; the other modes read them once every weight has storage.
        if os.environ.get("LLMX_LOAD_MODE") == "mapped":
            order = ["devices", "metadata", "weights", "fit", "allocate", "warm", "ready"]
        else:
            order = ["devices", "metadata", "fit", "allocate", "weights", "warm", "ready"]
        assert names == order and all(p["state"] == "done" for p in startup["phases"]), startup
        assert startup["phase"] == "ready" and "error" not in startup, startup
        assert abs(startup["elapsed_s"] - sum(p["seconds"] for p in startup["phases"])) < 0.5 and srv.get("/v1/health")["startup"]["elapsed_s"] == startup["elapsed_s"], startup
        weights = startup["phases"][names.index("weights")]
        assert weights["bytes_total"] > 0 and weights["bytes_done"] == weights["bytes_total"], weights
        # A file is named where its weights are streamed to a device; a host that reads its weights in place warms them, which names none.
        assert all(f["bytes_done"] == f["bytes_total"] for f in weights["files"]), weights
        assert sum(f["bytes_total"] for f in weights["files"]) <= weights["bytes_total"], weights
        # The start warms the passes a reply takes (docs/SERVER.md, Warm-up), and nothing of that warm-up is counted or kept.
        health = srv.get("/v1/health")
        since = health["requests"]["since_start"]
        assert since["finished"] == 0 and since["prompt_tokens"] == 0 and since["generated_tokens"] == 0, since
        assert health["work"]["since_start"] == {"prefilled_tokens": 0, "generated_tokens": 0}, health["work"]
        assert health["reuse"]["since_start"]["forks"] == 0 and health["requests"]["now"]["active"] == 0, health["reuse"]
        assert_fresh(health)
    finally:
        srv.close()
    return True


def check_log_held(model, cut=False, space=()):
    """A stderr that takes nothing holds no reply (docs/SERVER.md, The log): behind a pipe nobody reads once the server is up, requests one after another write more lines than it holds, and each still gets its reply.
    Read again at last, the pipe gives every line in order; where the system has SIGTERM the stop comes first, with the pipe still full, and the server leaves nothing unwritten and exits with 0.
    With `cut` a second SIGTERM comes in place of a reader, and ends the server as SIGTERM ends any process, which Popen gives as -15; under `space`, own_process_space's command, the server is process 1, which no default action ends, and must exit with 128 plus the signal.
    Returns the requests, the bytes of their lines and whether the stop was checked."""
    holds = 1 << 16 if sys.platform == "darwin" else 4096
    read, write = os.pipe()
    if sys.platform.startswith("linux"):
        import fcntl
        fcntl.fcntl(write, getattr(fcntl, "F_SETPIPE_SZ", 1031), holds)
    up, started = threading.Event(), []

    def start():
        # What the start writes is read; the read that waits as the server comes up takes one piece more, and then nobody reads.
        while not up.is_set():
            piece = os.read(read, 65536)
            if not piece:
                break
            started.append(piece)

    reader = threading.Thread(target=start, daemon=True)
    reader.start()
    try:
        proc, port, log = common.start_server(list(space) + [common.exe_path()] + common.device_args(["serve", model, "--max-seqs", "2"] + common.pool_args(model), "f32"), stderr=write, said=lambda: b"".join(started))
    finally:
        os.close(write)
    up.set()
    prompts, late = [], threading.Timer(300, proc.kill)
    try:
        for i in range(holds // 64):
            body = json.dumps({"prompt": "a" * (1 + i % 7), "max_tokens": 1, "temperature": 0}).encode()
            request = urllib.request.Request("http://127.0.0.1:%d/v1/generate" % port, data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=120) as r:
                    prompts.append(json.loads(r.read().decode("utf-8"))["prompt_tokens"])
            except TimeoutError:
                raise AssertionError("request %d had no reply for 120 s while nobody read the server's stderr, a pipe of %d bytes: the log held the scheduler" % (i + 1, holds)) from None
        # From here on only a server that never ends its log could hold the reads below, and the timer ends it.
        late.start()
        reader.join(60)
        assert not reader.is_alive(), "no line reached the pipe after the start"
        stops = sys.platform != "win32"
        stop = (lambda: signal_first(proc, signal.SIGTERM)) if space else (lambda: proc.send_signal(signal.SIGTERM))
        if stops:
            stop()
        if cut:
            until = time.time() + 60
            while proc.poll() is None and time.time() < until:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=5).close()
                except OSError:
                    break
                time.sleep(0.05)
            # The listener is closed; a moment later only the log is left to wait for.
            time.sleep(1)
            assert proc.poll() is None, "a server whose stderr was full at SIGTERM ended with %d before a second one" % proc.returncode
            stop()
            try:
                status = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                raise AssertionError("a second SIGTERM did nothing for 60 s to a server that waits for a stderr nobody reads") from None
            if space:
                assert status == 128 + signal.SIGTERM, "a second SIGTERM with stderr full ended the server as process 1 with %d" % status
            else:
                assert status == -signal.SIGTERM, "a second SIGTERM with stderr full ended the server with %d, not by the signal" % status
            return len(prompts), 0, True
        first = len(b"".join(started))
        text = b"".join(started)
        while stops or len(re.findall(rb"^request: .*\n", text, re.M)) < len(prompts):
            piece = os.read(read, 65536)
            if not piece:
                break
            text += piece
        status = proc.wait(timeout=60) if stops else 0
        assert status == 0, "a server whose stderr was full at SIGTERM exited with %d" % status
        said = [int(n) for n in re.findall(rb"^request: (\d+) prompt tokens .*\n", text, re.M)]
        assert said == prompts, "the log's request lines are not the requests in order: %s, not %s" % (said, prompts)
        assert len(text) - first > holds, "the lines nobody read, %d bytes, do not fill the pipe" % (len(text) - first)
        return len(prompts), len(text) - first, stops
    finally:
        late.cancel()
        common.stop_server(proc, log)
        reader.join(60)
        os.close(read)


def check_disk_exit(model):
    """The disk tier's directory over a server's life (docs/design/DISK-TIER.md, Crash safety and cleanup) on the synthetic model: a server stopped by SIGTERM exits with status 0 and leaves no directory; one killed leaves its directory, which the next server's sweep removes; under --disk-cache-keep SIGTERM leaves the directory marked kept, which the next server under keep adopts and removes; a cap and floor past the free space and a disk tier without a host tier are refused as the server starts."""
    if sys.platform == "win32":
        return False
    with tempfile.TemporaryDirectory(prefix="llmx_disk_") as root:
        srv = Server(model, *disk_flags(root))
        health = srv.wait(lambda h: h["reuse"]["disk"]["now"]["ready"] and h["reuse"]["disk"]["now"]["adopt"]["state"] == "done" and len(servers_in(root)) == 1, "a disk tier made", DISK_WAIT)
        # The tier's start: every file of the model read for its digest the first time, from the cache beside the entries the next.
        digest, adopt = health["reuse"]["disk"]["now"]["digest"], health["reuse"]["disk"]["now"]["adopt"]
        assert digest["state"] == "done" and digest["bytes_done"] == digest["bytes_total"] == os.path.getsize(model) and adopt["state"] == "done", (digest, adopt)
        assert terminate(srv) == 0 and not servers_in(root), servers_in(root)
        again = Server(model, *disk_flags(root))
        health = again.wait(lambda h: h["reuse"]["disk"]["now"]["ready"], "a disk tier made", DISK_WAIT)
        assert health["reuse"]["disk"]["now"]["digest"]["state"] == "cached", health["reuse"]["disk"]["now"]["digest"]
        assert terminate(again) == 0
        killed = Server(model, *disk_flags(root))
        killed.wait(lambda h: len(servers_in(root)) == 1, "a disk tier made", DISK_WAIT)
        left = servers_in(root)
        killed.close()
        assert servers_in(root) == left, servers_in(root)
        srv = Server(model, *disk_flags(root))
        srv.wait(lambda h: len(servers_in(root)) == 1 and servers_in(root) != left, "the killed server's directory swept", DISK_WAIT)
        assert terminate(srv) == 0 and not servers_in(root), servers_in(root)
        srv = Server(model, *disk_flags(root, "--disk-cache-keep"))
        srv.wait(lambda h: len(servers_in(root)) == 1, "a disk tier made", DISK_WAIT)
        assert terminate(srv) == 0, srv
        kept = servers_in(root)
        assert len(kept) == 1 and os.path.exists(os.path.join(root, kept[0], "kept")), kept
        srv = Server(model, *disk_flags(root, "--disk-cache-keep"))
        srv.wait(lambda h: len(servers_in(root)) == 1 and servers_in(root) != kept, "the kept directory adopted", DISK_WAIT)
        srv.close()
        for flags, reason in ((disk_flags(root)[:2] + ("--disk-cache-bytes", str(1 << 62), "--disk-cache-dir", root), "free in"),
                              (("--host-cache-bytes", "0", "--disk-cache-bytes", str(256 << 20), "--disk-cache-dir", root), "host cache holds none")):
            p = subprocess.run([common.exe_path()] + common.device_args(["serve", model, "--no-auth"] + list(flags) + ["--port", "0"] + common.pool_args(model), "f32"),
                               capture_output=True, text=True, errors="replace", timeout=120)
            assert p.returncode != 0 and reason in p.stderr, (flags, p.returncode, p.stderr[-400:])
    return True


def check_disk_keep(model):
    """Entries kept across a restart on the real model (docs/design/DISK-TIER.md, Keeping entries across a restart): three conversations of about 500 tokens take turns on a 1024-token pool with one slot under --disk-cache-keep, and SIGTERM writes what memory holds; the next server adopts the entries, and each conversation's follow-up reads its history back, reusing it, with the CLI's greedy text; a server killed right after SIGTERM leaves only whole entries, which the next adopts without an error. Returns the tokens the follow-ups reused."""
    if sys.platform == "win32":
        return None
    with open(os.path.join(os.path.dirname(__file__), "data", "wiki.test.raw"), encoding="utf-8") as f:
        text = f.read()
    n = 16
    with tempfile.TemporaryDirectory(prefix="llmx_keep_") as root:
        # Prompts read in passes of 16 rows measure no prompt rate, so a follow-up waits for its read however fast the device computes; read whole, a fast device would compute 448 tokens before the adopted file is read and reuse nothing.
        flags = ("--kv-tokens", "1024", "--max-seqs", "1", "--ubatch", "16") + disk_flags(root, "--disk-cache-keep", host=1 << 30, disk=4 << 30)
        srv = Server(model, *flags)
        first = []
        try:
            for part in (text[:2300], text[4000:6300], text[8000:10300]):
                reply = post_ok(srv, "/v1/generate", {"prompt": part, "max_tokens": n, "temperature": 0})
                # Past 449 tokens a device's tile takes one split whatever the length, so the follow-up, a longer prompt, may fork these rows on a device too.
                # 449 is a measured edge, not a derived one: where an MI50's profile gives this fixture's matrices one split (`split_blocks` in the Vulkan backend), so another profile or fixture moves it.
                assert reply["prompt_tokens"] >= 449, (part[:40], reply["prompt_tokens"])
                first.append(part + reply["text"])
            srv.wait(lambda h: h["reuse"]["disk"]["now"]["ready"] and h["reuse"]["disk"]["now"]["writing"], "a disk tier made", DISK_WAIT)
        except BaseException:
            srv.close()
            raise
        assert terminate(srv) == 0
        srv = Server(model, *flags)
        total = 0
        try:
            health = srv.wait(lambda h: h["reuse"]["disk"]["now"]["entries"] >= 3, "three entries adopted", DISK_WAIT)
            now = health["reuse"]["disk"]["now"]
            assert now["segments"] >= 3 and now["segments"] + now["states"] == now["entries"], health
            for k, more in enumerate((text[2300:2700], text[6300:6700], text[10300:10700])):
                prompt = first[k] + " " + more
                reply = post_ok(srv, "/v1/generate", {"prompt": prompt, "max_tokens": n, "temperature": 0})
                assert reply["text"] == cli_greedy_text(model, prompt, n), (k, reply["text"])
                assert reply["reused_tokens"] > 0, (k, reply)
                total += reply["reused_tokens"]
            health = srv.get("/v1/health")
            assert health["reuse"]["disk"]["since_start"]["hits"] >= 3 and health["reuse"]["disk"]["since_start"]["errors"] == 0, health
        except BaseException:
            srv.close()
            raise
        srv.proc.send_signal(signal.SIGTERM)
        srv.close()
        srv = Server(model, *flags)
        try:
            health = srv.wait(lambda h: h["reuse"]["disk"]["now"]["ready"] and h["reuse"]["disk"]["now"]["writing"], "a disk tier made", DISK_WAIT)
            assert health["reuse"]["disk"]["since_start"]["errors"] == 0, health
        finally:
            srv.close()
    return total

# A client that leaves is noticed within seconds wherever its request is, though nothing written to it fails: a whole reply, a streamed prompt, a request waiting for the one slot, and a client that shuts only its sending side.
# The server runs one slot and reads prompts one token a pass (the pool is POOL tokens), and every request left behind would run for thousands of passes, so a server that notices nothing fails here on any device.
POOL = 8192
LONG = POOL - 64


def leave_whole(srv):
    s = srv.open("/v1/generate", {"prompt": "Once upon a time", "max_tokens": LONG, "temperature": 0})
    srv.wait(lambda h: h["requests"]["now"]["active"] == 1, "the whole reply did not start")
    s.close()
    return "a whole reply whose client left"


def leave_prefill(srv):
    with open(os.path.join(os.path.dirname(__file__), "data", "wiki.test.raw"), encoding="utf-8") as f:
        long_prompt = f.read()[:28000]
    # About 6400 tokens, one a pass: the stream has sent only its head when the client leaves.
    s = srv.open("/v1/completions", {"prompt": long_prompt, "max_tokens": 8, "temperature": 0, "stream": True})
    s.recv(64)
    srv.wait(lambda h: h["requests"]["now"]["active"] == 1, "the long prompt did not start")
    s.close()
    return "a streamed prompt whose client left while it was read"


def leave_queued(srv):
    busy = srv.open("/v1/generate", {"prompt": "Once upon a time", "max_tokens": LONG, "temperature": 0, "stream": True})
    busy.recv(64)
    srv.wait(lambda h: h["requests"]["now"]["active"] == 1, "the busy request did not start")
    s = srv.open("/v1/generate", {"prompt": "The capital of France is", "max_tokens": 8, "temperature": 0})
    srv.wait(lambda h: h["requests"]["now"]["queued"] == 1, "the second request did not queue")
    s.close()
    # It leaves the queue while the slot's request, whose client stays, goes on.
    health = srv.wait(lambda h: h["requests"]["now"]["queued"] == 0, "a queued request whose client left stayed queued")
    assert health["requests"]["now"]["active"] == 1, health
    busy.close()
    return "a queued request whose client left"


def leave_half(srv):
    """A client that shuts its sending side and reads on is taken as gone: its request ends and the connection closes with no answer, not even an error."""
    s = srv.open("/v1/generate", {"prompt": "Once upon a time", "max_tokens": LONG, "temperature": 0})
    srv.wait(lambda h: h["requests"]["now"]["active"] == 1, "the whole reply did not start")
    s.shutdown(socket.SHUT_WR)
    s.settimeout(5)
    raw = b""
    try:
        part = s.recv(4096)
        while part:
            raw += part
            part = s.recv(4096)
    except socket.timeout:
        raise AssertionError("a client that shut its sending side: the connection stayed open")
    s.close()
    assert raw == b"", raw
    return "a whole reply whose client shut its sending side"


def settled(srv, what):
    """Nothing active or queued, and a request reaching the whole pool starts, which it can only once no request holds blocks, donors giving theirs up; its first token is enough."""
    srv.wait(lambda h: h["requests"]["now"]["active"] == 0 and h["requests"]["now"]["queued"] == 0, what + " stayed")
    s = srv.open("/v1/generate", {"prompt": "a", "max_tokens": POOL - 1, "temperature": 0, "stream": True})
    s.settimeout(5)
    raw = b""
    try:
        while b"\"id\"" not in raw:
            part = s.recv(4096)
            assert part, raw
            raw += part
    except socket.timeout:
        raise AssertionError(what + ": the pool's blocks did not come back")
    s.close()
    srv.wait(lambda h: h["requests"]["now"]["active"] == 0, "a request reaching the whole pool stayed after its client left")


def check_departed(model):
    srv = Server(model, "--max-seqs", "1", "--kv-tokens", str(POOL), "--ubatch", "1")
    try:
        for leave in (leave_whole, leave_prefill, leave_queued, leave_half):
            settled(srv, leave(srv))
    finally:
        srv.close()


def run_group():
    """Under a tensor width, the routes over a group: the synthetic model in the tensor-split fixtures' shape, which a group splits whole, held to the CLI on the same group as check_server holds the F32 model; the other checks' fixtures have shapes a group refuses."""
    with tempfile.TemporaryDirectory(prefix="llmx_server_") as directory:
        check_request_identity(directory)
        print("server: opening chat identity, concurrent health correlation, restart separation, cancellation and unchanged streamed text/usage  [ok]")
        model = os.path.join(directory, "tiny-split.gguf")
        f32.write_model(model, f32.tensors(True, config=tensor_split.CONFIG, vocab=tensor_split.VOCAB),
                        config=dict(tensor_split.CONFIG, context_length=f32.CONFIG["context_length"]), tokens=tensor_split.TOKENS)
        texts = ["a", "h\u00e9llo w\u00f6rld", "\u65e5\u672c\u8a9e", "\U0001f600", "<|endoftext|>", "<|im_start|>user\nhi<|im_end|>", ""]
        n = check_server(model, ["a", "ab", "abc", "abcdefg"], 6, 14, chat=False, texts=texts)
        print("server: the tensor-split shape at tensor width %d, %d prompts greedy-equal to the CLI alone and four at a time, a stream, a seeded repeat, refusals, "
              "the tokenize routes, a cancelled stream, the compatible completions and logprobs on the generate and completions routes  [ok]" % (common.tensor_width(), n))
    return True


def check_flash_mtp_http(tool=None):
    """Actual CLI sidecar wiring: unpaired/off and paired/on chat replies, whole and streamed."""
    if tool is None:
        tool = os.path.join(os.path.dirname(common.exe_path()), "llmx-server-spec-test" + (".exe" if os.name == "nt" else ""))
    with tempfile.TemporaryDirectory(prefix="llmx_flash_http_") as directory:
        exported = subprocess.run([tool, "--write-flash-http", directory], capture_output=True, timeout=30)
        assert exported.returncode == 0, (exported.stdout, exported.stderr)
        model, side = [os.path.join(directory, name) for name in ("model.gguf", "mtp.gguf")]
        prompt = "".join(chr(ord("a") + ((13 + i * 7) % 8 if i else 1)) for i in range(150))
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 64,
                "temperature": 0, "logprobs": True, "top_logprobs": 5}
        flags = ("--device", "cpu", "--threads", "1", "--dtype", "f32", "--cache-type-k", "f32", "--cache-type-v", "f32",
                 "--max-seqs", "1", "--ctx-size", "512", "--ubatch", "16", "--state-checkpoints", "0")
        replies, counts = [], []
        for drafter in ("off", side):
            srv = Server(model, *flags, "--drafter", drafter, *(() if drafter == "off" else ("--draft-max", "3")))
            try:
                health = srv.get("/v1/health")
                assert health["drafting"]["sources"] == ([] if drafter == "off" else [side]), health
                initial = health["drafting"]["since_start"]
                tokenized = post_ok(srv, "/v1/tokenize", {"messages": body["messages"]})
                assert tokenized["count"] == 151, tokenized
                whole = post_ok(srv, "/v1/chat", body)
                assert whole["finish"] == "length" and whole["tokens"] == 64 and whole["prompt_tokens"] == 151, whole
                assert whole["reused_tokens"] == 0, whole
                assert len(whole["ids"]) == len(whole["logprobs"]) == len(whole["top_logprobs"]) == 64, whole
                assert all(math.isfinite(x) for x in whole["logprobs"]), whole
                assert all(len(row) == 5 and all(math.isfinite(t["logprob"]) for t in row) for row in whole["top_logprobs"]), whole
                ordinary = srv.wait(lambda h: h["requests"]["now"]["active"] == 0, "Flash HTTP ordinary request stayed active")["drafting"]["since_start"]
                # The request line's passes: each step gives a token and each verify one more than it kept, and its drafts are the server's.
                steps, verifies, drafted, kept, pass_ms = last_request_passes(srv)
                assert steps + verifies + kept == 64 and pass_ms >= 0, (steps, verifies, drafted, kept, pass_ms)
                assert [drafted, kept] == [ordinary[key] - initial[key] for key in ("drafted", "kept")], (drafted, kept, initial, ordinary)
                assert (verifies > 0) == (drafter != "off") and kept <= drafted, (steps, verifies, drafted, kept)
                # A fresh server gives each transport the same initial adaptive drafting policy.
                srv.close()
                srv = None
                srv = Server(model, *flags, "--drafter", drafter)
                stream_start = srv.get("/v1/health")["drafting"]
                assert stream_start["sources"] == health["drafting"]["sources"] and stream_start["since_start"] == initial, stream_start
                events = srv.stream("/v1/chat", dict(body, stream=True))
                assert events[-1] is None and events[-2]["done"] and events[-2]["finish"] == "length" and events[-2]["tokens"] == 64, events
                assert [e["id"] for e in events if e and "id" in e] == whole["ids"], events
                assert "".join(e.get("text", "") for e in events if e) == whole["text"], events
                assert stream_logprobs("/v1/chat", events) == {k: whole[k] for k in ("logprobs", "top_logprobs")}, events
                finished = srv.wait(lambda h: h["requests"]["now"]["active"] == 0, "Flash HTTP request stayed active")
                count = finished["drafting"]["since_start"]
                # Each source's counts by position add up to the whole, and a position reached was fed, and kept only where reached.
                sources = count["by_source"]
                assert [x["source"] for x in sources] == ["proposer", "history 8-15", "history 16-31", "history 32-127", "history 128+"], sources
                for i, row in enumerate(count["by_position"]):
                    at = [x["by_position"][i] for x in sources if i < len(x["by_position"])]
                    assert sum(a[0] for a in at) == row["drafted"] and sum(a[1] for a in at) == row["kept"], (i, row, at)
                    assert all(a[1] <= a[2] <= a[0] for a in at), (i, at)
                for before, after in ((initial, ordinary), (initial, count)):
                    assert after["failed"] == 0 and after["own_history"]["drafted"] == 0, after
                    drafted, kept = [after[key] - before[key] for key in ("drafted", "kept")]
                    if drafter == "off":
                        assert drafted == kept == 0, (before, after)
                    else:
                        assert drafted > 0 and 0 <= kept <= drafted, (before, after)
                replies.append({k: whole[k] for k in ("ids", "text", "logprobs", "top_logprobs", "finish", "tokens", "prompt_tokens")})
                counts.append((ordinary, count))
            finally:
                if srv is not None:
                    srv.close()
        assert replies[0] == replies[1], replies
        print("server: Flash HTTP unpaired/off and paired/on chat whole/stream identity, whole %d/%d and stream %d/%d drafts kept, zero failures  [ok]"
              % (counts[1][0]["kept"], counts[1][0]["drafted"], counts[1][1]["kept"], counts[1][1]["drafted"]))


def lanes():
    """How many of the real model's checks run side by side: four on the CPU where the machine has the CPUs of four commands at their automatic worker count, as a build host that limits it has, else one."""
    return 4 if os.environ.get("LLMX_DEVICE", "cpu") == "cpu" and (os.cpu_count() or 1) >= 4 * threads.expected_automatic() else 1


def side_by_side(checks, count):
    """Run `checks`, (call, line of its result) each, `count` at a time in their order, printing each one's line as it ends.
    The first failure, or a signal that stops the run, starts no further check, kills the running ones' servers and is raised."""
    ended, failures = threading.Event(), []

    def start(call):
        if ended.is_set():
            raise concurrent.futures.CancelledError()
        try:
            return call()
        except BaseException as e:
            failures.append(e)
            ended.set()
            raise

    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        running = {pool.submit(start, call): line for call, line in checks}
        try:
            for done in concurrent.futures.as_completed(running):
                print("server: " + running[done](done.result()), flush=True)
        except BaseException as e:
            ended.set()
            pool.shutdown(wait=False, cancel_futures=True)
            for srv in list(Server.live):
                srv.proc.kill()
            # A check that ended because of the failure may be read before the one that failed.
            raise failures[0] if failures and isinstance(e, Exception) else e


def real_model(real, excerpt, texts):
    """The checks on the real model, each on servers of its own, so `lanes()` of them run at once, the longest first."""
    name = os.path.basename(real)
    prompts = ["The capital of France is", "Once upon a time", "def fib(n):", "The three laws of"]
    side_by_side([
        (lambda: check_server(real, prompts, 16, 4000, chat=True, texts=texts, prefix=excerpt), lambda n:
         "%s, %d prompts greedy-equal to the CLI alone and four at a time, a stream, a seeded repeat, refusals, the tokenize routes, a cancelled stream, a chat turn, the compatible routes, logprobs on every route and a reused prefix  [ok]" % (name, n)),
        (lambda: check_paused_prefill(real), lambda _: "%s, a prompt paused while prefilling with its values alone  [ok]" % name),
        (lambda: check_uncapped(real), lambda _: "%s, uncapped requests paused and resumed with their values alone  [ok]" % name),
        (lambda: check_context_overflow_real(real, excerpt), lambda cuts:
         "%s, a chat past a 2048-token pool with --context-overflow shift cut by %s messages at turn ends, the turn after a cut reusing it, and a text prompt in the chat format cut at a turn end  [ok]" % (name, cuts)),
        (lambda: check_conversation(real, excerpt), lambda turns: "%s, a %d-turn conversation past half the pool reusing its history on every follow-up  [ok]" % (name, turns)),
        (lambda: check_ignore_eos_real(real), lambda r:
         "ignore_eos on %s, a greedy reply that ends at its end token after %d tokens running to %d through generate, chat "
         "and the four routes, greedy and seeded, a stop text still ending it, beside requests without it  [ok]" % ((name,) + r)),
        (lambda: check_long_lookup(real, excerpt), lambda r:
         "%s, a copying reply with lookup at --draft-max 127 is generate's greedy text with and without drafts, drafts fed to position %d and %d kept  [ok]" % ((name,) + r)),
        (lambda: check_disk_keep(real), lambda kept:
         "SKIP the disk tier's keep check - no SIGTERM on Windows" if kept is None else
         "%s, three conversations written to disk at SIGTERM under --disk-cache-keep, adopted by the next server and read back (%d tokens reused) with the CLI's greedy text, and a server killed during its flush leaving only whole entries  [ok]" % (name, kept)),
        (lambda: check_host_tier(real), lambda promoted:
         "%s, two conversations alternating on a pool that holds one, each follow-up promoting its donor from host memory (%d tokens reused) with the CLI's greedy text, none without the host tier  [ok]" % (name, promoted)),
        (lambda: check_limits(real), lambda _: "%s, the limits  [ok]" % name),
        (lambda: check_seeded(real), lambda _: "%s, seeded requests equal to the CLI on four sampler paths  [ok]" % name),
        (lambda: check_tool_calls_real(real), lambda r:
         "%s, asked for the weather with a weather tool, calls it with %s whole and streamed, finish_reason tool_calls, and answers its result: %r  [ok]" % (name, r[0], r[1][:80])),
        (lambda: check_reprefill(real), lambda r:
         "%s, a chat follow-up reusing %d tokens of a %d-token first turn and its reply, read again while idle, with its reply on a fresh server  [ok]" % ((name,) + r)),
        (lambda: check_reprefill_reasoning(real), lambda r:
         "%s, a chat follow-up sending the reply's reasoning back under the Qwen 3.8 template reusing %d tokens of a %d-token first turn and its reply  [ok]" % ((name,) + r)),
        (lambda: check_unrelated_donor(real), lambda _: "%s, a follow-up consuming the turn it repeats while an unrelated donor stays  [ok]" % name),
        (lambda: check_departed(real), lambda _: "%s, clients leaving a whole reply, a prefill and the queue, and one shutting its sending side  [ok]" % name),
        (lambda: check_job_wait_said_once(real), lambda _: "%s, a read-ahead job waiting for spare room while its reply grows says so once  [ok]" % name),
    ], lanes())


def run(require=False):
    if not server_mix_tool.run():
        return False
    check_fresh_rule()
    if common.f32_cache_skip("server"):
        return common.SKIPPED
    if common.tensor_width() > 1:
        return run_group()
    if os.environ.get("LLMX_DEVICE", "cpu") == "cpu":
        tool = os.path.join(os.path.dirname(common.exe_path()), "llmx-server-spec-test" + (".exe" if os.name == "nt" else ""))
        if os.path.isfile(tool):
            check_flash_mtp_http(tool)
        elif require:
            raise AssertionError("Flash HTTP fixture exporter missing: " + tool)
        else:
            print("server: SKIP Flash HTTP - build llmx-server-spec-test beside the executable")
    with tempfile.TemporaryDirectory(prefix="llmx_server_") as directory:
        check_request_identity(directory)
        print("server: opening completion id, concurrent health correlation, restart separation, cancellation and unchanged streamed text/usage  [ok]")
        # Every reply that names the model carries its file name, so the synthetic model's holds a byte that is not UTF-8 where the file system takes one (Linux), and characters beyond ASCII elsewhere.
        # On Windows a name read in the system code page instead of as UTF-8 fails only where one of its UTF-8 bytes has no mapping there, so U+00E1 brings 0xA1 for code page 1257, U+00E0 brings 0xA0 for 932, and U+4E2D breaks 936, 949 and 950.
        name = "tiny-f32-\udcff.gguf" if sys.platform.startswith("linux") else "tiny-f32-\u00e1\u00e9\u00e0\u4e2d.gguf"
        model = os.path.join(directory, name)
        f32.write_model(model, f32.tensors(True))
        check_dtype(model)
        # The synthetic model's context is 16 tokens: prompt plus tokens stay inside it.
        # One token a byte and no special token: text beyond ASCII splits inside its characters, a special token's text reads as its bytes, and the longest text runs past the 16-token context, which the route counts rather than refuses.
        texts = ["a", "h\u00e9llo w\u00f6rld", "\u65e5\u672c\u8a9e", "\U0001f600", "<|endoftext|>", "<|im_start|>user\nhi<|im_end|>", ""]
        n = check_server(model, ["a", "ab", "abc", "abcdefg"], 6, 14, chat=False, texts=texts)
        print("server: synthetic F32 model, %d prompts greedy-equal to the CLI alone and four at a time, a stream, "
              "a seeded repeat, refusals, the tokenize routes, a cancelled stream, the compatible completions, logprobs on the generate and completions routes, its file name as UTF-8 in every reply  [ok]" % n)
        check_unencodable(directory)
        print("server: synthetic F32 model without the byte token q, a text holding it refused alike by /v1/tokenize, /v1/generate and /v1/chat  [ok]")
        check_connection_cap(model)
        print("server: synthetic F32 model, connections past the seats, the queue and the reserve answered 503 and served again once they left  [ok]")
        check_orderly_close(model)
        print("server: synthetic F32 model, a reply read whole by a client that sent more than its request, and clients that stay after their replies taking no place  [ok]")
        check_auth(model, directory)
        print("server: synthetic F32 model, a key file's keys admitted, requests without or with a wrong key refused with 401 on the head, /v1/live open, a server without a key flag refused  [ok]")
        check_json_bodies(model)
        print("server: synthetic F32 model under --no-auth, a body that is not application/json refused with 415  [ok]")
        check_methods_and_stop(model)
        print("server: synthetic F32 model, a known path asked with another method answered 405 with Allow in its shape, a stop that is not texts refused with 400  [ok]")
        check_reasoning(os.path.join(directory, "reasoning.gguf"))
        checked = check_tool_messages(os.path.join(directory, "tools.gguf"))
        print("server: conversations with tool calls as a client sends them, %d renders under the pinned templates, are the reference's as the server hands them on, "
              "a refusal where the reference raises, answered on the chat routes, malformed calls refused with 400, and a template variable written 1.0 a float  [ok]" % checked)
        rendered = check_tool_calls(directory)
        print("server: a reply of a tool call in the JSON, the function, the segment and the DSML format given in the compatible shape whole and streamed with finish_reason tool_calls, as text on /v1/chat, "
              "tool_choice none the request without tools, the loop's second request reusing the reply, the refusals, two DSML calls in one block, a list argument as a list under six schemas and a string under a string's, and %d renders with tools as the reference's  [ok]" % rendered)
        print("server: an assistant turn with its reasoning in the content, in reasoning_content or null beside it renders as chat renders its own reply, "
              "and whole in both under a template without reasoning; two chat turns under a Qwen 3.8 template are the reference's renders; "
              "/v1/tokenize counts each as the chat routes read it; a bad reasoning_content and a conversation the template raises on answer 400  [ok]")
        check_api_fields(model, directory)
        print("server: the compatible routes refuse tools, tool_choice, response_format, logit_bias, best_of, echo, suffix, reasoning_effort, n and a prompt array of several, "
              "ignore the fields with a harmless default, read presence_penalty, frequency_penalty and min_p alike on the server and the CLI with neutral values changing nothing, "
              "leave a stop text out of the reply whole and streamed, accept null content beside tool_calls and the developer role, and report cached tokens  [ok]")
        check_reply_end(directory)
        print("server: a reply cut inside a character after the start of a stop text keeps its order on the compatible routes, whole and streamed  [ok]")
        # The synthetic mixture of experts, each prompt's ids alone equal to its ids four at a time, where a pass routes one request's prompt rows beside another's decode rows.
        # On a device its routed layers run on the host with prompts from extent 3 streamed, so a pass holds streamed prompt rows beside host decode rows; those flags need a device, so the CPU and a device list run the model without them.
        device = os.environ.get("LLMX_DEVICE", "cpu")
        if "," not in device:
            routed = os.path.join(directory, "tiny-moe.gguf")
            f32.write_model(routed, moe.tensors(), config=moe.CONFIG, arch="qwen3moe")
            host = device != "cpu"
            n = check_mixed(routed, ["a", "ab", "abc", "abcdefg", "abcd", "b"], 6,
                            ("--cpu-moe", "--moe-stream-from", "3") if host else ())
            print("server: synthetic MoE model, %s, %d prompts alone and four at a time  [ok]"
                  % ("experts on the host and long prompts streamed" if host else "on the CPU", n))
            if host:
                check_stream_reuse(directory)
                print("server: synthetic MoE model, experts on the host and long prompts streamed, a prompt forking a finished prompt's block giving its values alone  [ok]")
        modes = check_experts(directory)
        check_failed_read(directory)
        print("server: synthetic MoE model, /v1/health's experts object in modes %s, its picks, pulls and bytes those of the rows served, null for a dense model  [ok]" % ", ".join(modes))
        check_no_turns_line(model)
        print("server: a server without host memory for evicted prefixes says at its start that uncapped requests filling the pool do not take turns, with the flag and both sizes, and one given a tier that holds a history, or on the CPU at its default, says nothing  [ok]")
        check_ctx_past_context(os.path.join(directory, "overflow.gguf"))
        print("server: a request limit past the model's context refused at start with both numbers and the pool's flag  [ok]")
        cuts = check_context_overflow(os.path.join(directory, "overflow.gguf"))
        shifts = check_reply_shift(os.path.join(directory, "shift.gguf"))
        print("server: with --context-overflow shift, an uncapped reply past the pool goes on as one reply on the routes, whole and streamed, after %d shifts, "
              "each part the reply of the history the same cut keeps, until a stop text, one spanning a shift included; under refuse it ends with length  [ok]" % shifts)
        check_no_turns_whole_block(os.path.join(directory, "overflow.gguf"))
        froms = check_agent_turn_cut(os.path.join(directory, "overflow.gguf"))
        print("server: with --context-overflow shift, an agent turn past the pool cut at its exchanges, kept from messages %s as it grows, its calls and results together and its reply that of the kept messages, "
              "and refused where its system and user messages or its newest exchange alone do not fit  [ok]" % froms)
        print("server: a prompt that leaves a token of the pool served to the limit and one past it refused with its numbers on the four routes, and with --context-overflow shift a chat of six turns cut by %s messages, "
              "each reply and prompt those of the kept messages sent alone, and a text prompt cut by a step after its first rows  [ok]" % cuts)
        plain, runs, renders, count = check_message_ends(os.path.join(directory, "overflow.gguf"))
        print("server: with --context-overflow shift, message ends placed by the end tokens and one render under a template with a system block of its own, "
              "a chat under a template that raises without a user message cut by %s messages without end tokens and by %s with tool results sharing an end token, as without the raise, "
              "a chat of %d messages cut after %s renders, and the time to first token counting the render and the cut  [ok]" % (plain, runs, count, renders))
        check_mxfp4(directory)
        check_disk_identity(directory)
        print("server: two models of three shards that share their first shard and differ in their tensors have different disk identities, each naming every file's digest  [ok]")
        check_rope(model, directory)
        print("server: synthetic F32 model under --yarn 2, /v1/health's rope, its greedy reply equal to the CLI's, its logits unlike the unscaled rope's and a disk identity of its own for each rope  [ok]")
        space = own_process_space()
        if check_startup(model, directory, space):
            print("server: a server whose model is a pipe answers /v1/health with 503 and its start's record while it reads the metadata, every other route 503, "
                  "a SIGTERM ending it within seconds and a fault in the file ending it nonzero, and a server that serves keeps its record, every phase done  [ok]")
            print("server: SIGTERM and SIGINT end a starting server that is process 1  [ok]" if space else "server: SKIP the signals to process 1 - no process namespace of its own here")
        else:
            print("server: SKIP the startup checks - no pipes or SIGTERM on Windows")
        requests, unread, stopped = check_log_held(model)
        print("server: %d requests, each with its reply behind a stderr pipe nobody reads, %d bytes of log past what it holds, every line there in order once read%s  [ok]"
              % (requests, unread, ", after a SIGTERM the full pipe did not cut short" if stopped else ""))
        if stopped:
            check_log_held(model, cut=True)
            print("server: a second SIGTERM ends a server that waits for a stderr nobody reads, by the signal  [ok]")
            if space:
                check_log_held(model, cut=True, space=space)
                print("server: a second SIGTERM ends such a server as process 1 too  [ok]")
        if check_disk_exit(model):
            print("server: synthetic F32 model, a disk tier's directory gone after SIGTERM, a killed server's swept by the next, a kept one adopted, and a tier past the free space or without a host tier refused  [ok]")
        else:
            print("server: SKIP the disk tier's exit checks - no SIGTERM on Windows")
        k, n = check_ignore_eos_synthetic(directory)
        print("server: ignore_eos on the synthetic model, a greedy reply that ends at its end token after %d tokens running to %d through the CLI "
              "and the server, greedy and seeded, uncapped to the context, which the CLI given the room also fills, beside requests without it, and refused unless a boolean  [ok]" % (k, n))
    real = baseline.find_fixture(baseline.BASELINE_MODELS[0])
    if real:
        with open(os.path.join(os.path.dirname(__file__), "data", "baseline_perplexity.json"), encoding="utf-8") as f:
            excerpt = json.load(f)["text"]
        # The tokenizer golden's texts: whitespace, digits, text beyond ASCII, emoji, special tokens and a soft hyphen.
        with open(baseline.GOLDEN, encoding="utf-8") as f:
            texts = [case["text"] for case in json.load(f)["cases"]] + [""]
        real_model(real, excerpt, texts)
    else:
        print("server: SKIP real-model pass - fixture model not on disk")
    return True
