"""Exercise the actual companion client against a loopback search fixture."""

import base64
import contextlib
import hashlib
import io
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
import zlib
from unittest import mock
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import photo
import proxy
import search

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/chat_ui"))
import tools as chat_tools
from tools import ToolRegistry


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        params = parse_qs(urlsplit(self.path).query)
        self.server.calls.append((self.path, self.headers.get("Authorization")))
        if params["q"] == ["redirect"]:
            self.send_response(302)
            self.send_header("Location", "/other")
            self.end_headers()
            return
        if params["q"] == ["failure"]:
            self.send_response(500)
            self.end_headers()
            return
        if params["q"] == ["slow"]:
            time.sleep(0.5)
        if params["q"] in (["garbage"], ["slow"]):
            with contextlib.suppress(OSError):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"not json" if params["q"] == ["garbage"] else b'{"results": []}')
            return
        items = [{"url": "javascript:alert(1)"}, None]
        for i in range(25):
            item = {"url": f"https://page.test/{i}", "title": f"Item {i}",
                    "content": "Summary", "engine": "Fixture", "length": "42",
                    "thumbnail_src": f"https://thumb.test/{i}"}
            if i:
                item["img_src"] = f"https://image.test/{i}"
            items.extend([item, item])
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        payload = {"results": items}
        if params["q"][0] in ("empty", "timeout"):
            payload["results"] = []
        if params["q"][0] in ("timeout", "partial"):
            payload["unresponsive_engines"] = [["example", "timeout"]]
        self.wfile.write(json.dumps(payload).encode())


@contextlib.contextmanager
def serve(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server, f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


class Browser(BaseHTTPRequestHandler):
    """A stand-in for the browser service's DevTools endpoint: one page whose scripts the test answers."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.hosts.append(self.headers.get("Host"))
        if self.headers.get("Host") != "localhost":
            self.send_response(500)
            self.end_headers()
            return
        if self.path == "/json/version":
            body = json.dumps({"webSocketDebuggerUrl": "ws://localhost/devtools/browser/fixture"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        key = self.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC11B65"
        accept = base64.b64encode(hashlib.sha1(key.encode()).digest()).decode()
        self.wfile.write(f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                         f"Sec-WebSocket-Accept: {accept}\r\n\r\n".encode())
        self.wfile.write(b"\x89\x00")
        while True:
            head = self.rfile.read(2)
            if len(head) < 2:
                return
            size = head[1] & 127
            if size >= 126:
                size = int.from_bytes(self.rfile.read(2 if size == 126 else 8), "big")
            mask = self.rfile.read(4)
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(self.rfile.read(size)))
            if head[0] & 15 == 10:
                self.server.pongs += 1
                continue
            message = json.loads(data)
            self.server.methods.append(message["method"])
            self.server.messages.append(message)
            if message["params"].get("expression") == search.EXTRACT % search.PAGE_TEXT and "flood" in self.server.page:
                return self.flood(*self.server.page["flood"])
            if message["params"].get("expression") in (photo.LINKS, photo.BING_ROWS, photo.TINEYE_ROWS) and "moves" in self.server.page:
                # The page moves while its links are read, after the last check of its address; broken also fails the read.
                self.server.page["url"] = self.server.page["moves"]
            refused = message["method"] in self.server.page.get("errors", ()) or \
                (message["params"].get("expression") == photo.LINKS and self.server.page.get("broken"))
            reply = json.dumps(dict(id=message["id"], **({"error": {"message": "refused"}} if refused else
                                                        {"result": self.answer(message)}))).encode()
            # An event before the reply, which the client skips, and the reply in two fragments.
            event = json.dumps({"method": "Page.frameNavigated", "params": {}}).encode()
            self.wfile.write(b"\x81" + bytes([len(event)]) + event)
            half = len(reply) // 2
            for opcode, part in ((0x01, reply[:half]), (0x80, reply[half:])):
                self.wfile.write(bytes([opcode]) + bytes([126]) + len(part).to_bytes(2, "big") + part)

    def flood(self, frames, size):
        """A reply larger than the client takes, as frames of size bytes, until the client closes the connection."""
        piece = b"x" * 65536
        with contextlib.suppress(OSError):
            for n in range(frames):
                self.wfile.write(bytes([0x80 if n == frames - 1 else 0x01 if n == 0 else 0x00, 127]) + size.to_bytes(8, "big"))
                for _ in range(size // len(piece)):
                    self.wfile.write(piece)

    def answer(self, message):
        page, params = self.server.page, message["params"]
        if message["method"] == "Target.createTarget":
            return {"targetId": "tab"}
        if message["method"] == "Target.attachToTarget":
            return {"sessionId": "session"}
        if message["method"] == "Target.createBrowserContext":
            return {"browserContextId": "context"}
        if message["method"] == "Page.createIsolatedWorld":
            return {"executionContextId": 7}
        if message["method"] == "Browser.getVersion":
            return {"userAgent": "Mozilla/5.0 HeadlessChrome/140.0.0.0 Safari/537.36"}
        if message["method"] == "Page.navigate":
            page["url"] = page["start"]
            return {"errorText": page["refused"]} if "refused" in page else {}
        if message["method"] != "Runtime.evaluate":
            return {}
        script = params["expression"]
        if script == photo.STATE:
            value = [page["url"], page["url"] == CHALLENGE]
        elif script.startswith(photo.READY.split("%s")[0]):
            value = page.get("ready", True)
        elif script.startswith(photo.PICK.split("%s")[0]):
            file = json.loads(script[len(photo.PICK.split("%s")[0]):-1])
            value = page.get("input", True)
            if value:
                page["uploads"].append((file["type"], file["name"], base64.b64decode(file["data"]), file["selector"]))
                page["url"] = page["after"]
        elif script in (photo.BING_ROWS, photo.TINEYE_ROWS):
            value = page["rows"]
        elif script == search.PROGRESS:
            value = ["complete", 100]
        elif script == search.EXTRACT % search.PAGE_TEXT:
            value = page["extract"]
        elif script.startswith("document.readyState") or script == "location.href":
            value = page["url"]
        elif script.startswith("window.scrollBy"):
            page["url"], value = page.get("late", page["url"]), None
            page["scrolls"] = page.get("scrolls", 0) + 1
        elif script == photo.DECLINE:
            value = page.pop("consent", False)
            if value:
                page["url"] = "https://www.google.com/imghp?hl=en"
        elif script.startswith(photo.UPLOAD.split("%s")[0]):
            file = json.loads(script[len(photo.UPLOAD.split("%s")[0]):-1])
            page["uploads"].append((file["type"], file["name"], base64.b64decode(file["data"]), file["action"]))
            page["url"] = page["after"]
            value = True
        elif script == photo.LINKS:
            time.sleep(page.get("slow", 0))
            value = page["links"]
        else:
            value = None
        return {"result": {"value": value}}


# The address the stand-in browser's page reports as a verification page.
CHALLENGE = "https://engine.test/challenge"


@contextlib.contextmanager
def browser(**page):
    with serve(Browser) as (server, url):
        server.hosts, server.methods, server.messages, server.pongs = [], [], [], 0
        server.page = dict(dict(start="https://www.google.com/imghp?hl=en", after="https://www.google.com/search?vsrid=x",
                                links=[], uploads=[]), **page)
        yield server, url


def chunk(kind, data=b""):
    return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")


class PhotoTests(unittest.TestCase):
    def test_yandex_json_upload_and_scripted_results(self):
        state = {"initialState": {
            "cbirPreview": {"imageExpired": False, "cbirId": "123/abc"},
            "cbirSites": {"sites": [
                {"title": 'Chair & "wood"', "url": "https://furniture.test/chair", "description": "Memory module  M393A4K40CB2-CTD"},
                {"title": "Duplicate", "url": "https://furniture.test/chair"},
                {"title": "Unsafe", "url": "https://public.test\\@127.0.0.1/"},
                {"title": "Provider session", "url": "https://avatars.mds.yandex.net/get-images-cbir/123/abc/orig"},
                {"title": "Script", "url": "javascript:alert(1)"},
            ]},
            "cbirSimilar": {"thumbs": [
                {"title": "Visual candidate", "linkUrl": "https://furniture.test/visual"},
            ]},
            "serpList": {"items": {"keys": ["item"], "entities": {
                "item": {"alt": "Another chair", "origUrl": "https://furniture.test/back.jpg"},
                "unlisted": {"alt": "Server configuration", "origUrl": "https://other.test/ignore"},
            }}},
        }}
        page = ('<div data-state="bad json"></div><div data-state="' + escape(json.dumps(state), quote=True) +
                '"></div><a href="https://unrelated.test/"><img></a>').encode()
        upload = json.dumps({"url": "//avatars.mds.yandex.net/get-images-cbir/123/abc/preview"}).encode()
        def reply(content, mime):
            response = mock.Mock(status=200)
            response.headers.get_content_type.return_value = mime
            response.read.return_value = content
            return contextlib.nullcontext(response)

        def request(first, second=None):
            with mock.patch.object(photo, "HTTPSConnection") as connection:
                client = connection.return_value
                client.getresponse.side_effect = [first] + ([second] if second else [])
                result = photo.yandex_matches("image/png", b"fixture", time.monotonic() + 2)
                return result, client.request.call_args_list, connection.call_args_list

        (status, rows), calls, hosts = request(reply(upload, "application/json"), reply(page, "text/html"))
        self.assertEqual(status, "Candidates found.")
        self.assertEqual(rows, [{"title": 'Chair & "wood"', "url": "https://furniture.test/chair",
                                 "domain": "furniture.test", "snippet": "Memory module M393A4K40CB2-CTD"},
                                {"title": "Visual candidate", "url": "https://furniture.test/visual",
                                 "domain": "furniture.test"},
                                {"title": "Another chair", "url": "https://furniture.test/back.jpg",
                                 "domain": "furniture.test"}])
        self.assertEqual([call.args[0] for call in hosts], ["yandex.com", "yandex.com"])
        self.assertEqual([call.args[0] for call in calls], ["POST", "GET"])
        target = urlsplit(calls[0].args[1])
        self.assertEqual(target.path, "/images-apphost/image-download")
        self.assertEqual(parse_qs(target.query)["images_avatars_namespace"], ["images-cbir"])
        self.assertEqual(calls[0].args[2], b"fixture")
        self.assertEqual(calls[0].args[3]["Content-Type"], "image/png")
        self.assertIsNone(calls[1].args[2])
        self.assertEqual(parse_qs(urlsplit(calls[1].args[1]).query)["cbir_id"], ["123/abc"])
        # The international site in English: lang=en on the upload and the results page, and the header on both.
        for call in calls:
            self.assertEqual(parse_qs(urlsplit(call.args[1]).query)["lang"], ["en"])
            self.assertEqual(call.args[3]["Accept-Language"], "en-US,en;q=0.9")
        # A redirect to a results page that leaves the language out gets it back, and keeps the header.
        moved = mock.Mock(status=302)
        moved.getheader.return_value = "/images/search?cbir_id=123/abc&lang=ru"
        (status, _), calls, hosts = request(contextlib.nullcontext(moved), reply(page, "text/html"))
        self.assertEqual(status, "Candidates found.")
        self.assertEqual(parse_qs(urlsplit(calls[1].args[1]).query), {"cbir_id": ["123/abc"], "lang": ["en"]})
        self.assertEqual(calls[1].args[3]["Accept-Language"], "en-US,en;q=0.9")

        bad = json.dumps({"url": "https://elsewhere.test/get-images-cbir/123/abc/preview"}).encode()
        (status, rows), calls, _ = request(reply(bad, "application/json"))
        self.assertIn("did not accept", status)
        self.assertEqual(rows, [])
        self.assertEqual(len(calls), 1)

        for preview, expected in (({"cbirId": "", "imageExpired": False}, "did not return"),
                                  ({"cbirId": "123/abc", "imageExpired": False}, "No visual matches"),
                                  ({"cbirId": "123/abc", "imageExpired": True}, "expired")):
            empty = {"initialState": {"cbirPreview": preview, "cbirSites": {"sites": []},
                                      "cbirSimilar": {"thumbs": []}, "serpList": {"items": {"keys": [], "entities": {}}}}}
            page = ('<div data-state="' + escape(json.dumps(empty), quote=True) + '"></div>').encode()
            (status, rows), _, _ = request(reply(page, "text/html"))
            self.assertIn(expected, status)
            self.assertEqual(rows, [])

    def test_provider_deadline(self):
        # A provider can keep sending small chunks without ever hitting a socket timeout.
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "slow.py"
            worker.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            with mock.patch.object(photo, "__file__", str(worker)), \
                    mock.patch.object(photo, "HTTPSConnection") as connection:
                response = mock.Mock(status=200)
                response.headers.get_content_type.return_value = "text/html"
                response.read.side_effect = lambda size: time.sleep(0.5) or b"<html></html>"
                connection.return_value.getresponse.return_value = contextlib.nullcontext(response)
                before = time.monotonic()
                result = photo.upload(photo.PROVIDERS[0], "image/png", b"fixture", before + 0.3)
                self.assertEqual(result, ("Timed out.", []))
                self.assertLess(time.monotonic() - before, 5)

    def test_jpeg_scan_privacy(self):
        def segment(marker, data):
            return b"\xff" + bytes([marker]) + (2 + len(data)).to_bytes(2, "big") + data

        # Two entropy-coded scans with stuffed FF, a restart and an intervening comment.
        head = b"\xff\xd8" + segment(0xc2, bytes.fromhex("08 0001 0001 01 01 11 00"))
        scan = segment(0xda, bytes.fromhex("01 01 00 00 00 00")) + b"\x18\xff\x00\x02\xff\xd0\x03"
        gps = b"Exif\x00\x00GPS-54.3"
        private = b"".join(segment(i, gps) for i in range(0xe0, 0xf0))
        data = head + private + scan + segment(0xfe, gps) + scan + b"\xff\xd9"
        with mock.patch.object(photo, "upload", return_value=("OK", [{"title": "test"}])) as send:
            handler = object.__new__(photo.PhotoSearch)
            handler.server = mock.Mock(ready=0, cooldown={})

            def search(raw):
                handler.query("search_image_yandex", {"image": "data:image/jpeg;base64," + base64.b64encode(raw).decode()})

            search(data + gps)
            self.assertEqual(send.call_args.args[2], head + scan + scan + b"\xff\xd9")
            send.reset_mock()
            handler.server.ready = 0
            for bad in (data[:-1], head + b"\xff\xe1\xff\xff" + gps, head + b"\xff\xe1\x00\x01", head + b"\xff\xd9"):
                with self.assertRaises(ValueError):
                    search(bad)
            send.assert_not_called()

    def test_synthetic_check(self):
        image = photo.synthetic_png()
        self.assertEqual(photo.clean_png(image), image)
        with mock.patch.object(photo, "yandex_matches", return_value=("Candidates found.", [{"title": "Fixture"}])) as send:
            result = photo.check()
        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["provider"], "Yandex Images")
        send.assert_called_once()
        self.assertEqual(send.call_args.args[:2], ("image/png", image))

    def test_lens_falls_back_to_yandex_only_after_it_fails(self):
        image = photo.synthetic_png()
        args = {"image": "data:image/png;base64," + base64.b64encode(image).decode()}
        yandex, lens, bing, tineye = photo.PROVIDERS
        empty = "No visual matches returned.", []
        declined = "Provider declined the request.", []
        success = "Candidates found.", [{"title": "Fixture", "url": "https://example.test/fixture"}]
        # tool, cooldowns, each provider's reply, providers the photo reaches, the provider that answers
        scenarios = (
            ("search_image_yandex", {}, {yandex: success}, [yandex], yandex),
            ("search_image_yandex", {}, {yandex: empty}, [yandex], None),
            ("search_image_yandex", {}, {yandex: declined}, [yandex], None),
            ("search_image_yandex", {yandex: 100}, {}, [], None),
            ("search_image_yandex", {lens: 100}, {yandex: success}, [yandex], yandex),
            ("search_image_lens", {}, {lens: success}, [lens], lens),
            ("search_image_lens", {}, {lens: empty, yandex: success}, [lens, yandex], yandex),
            ("search_image_lens", {}, {lens: declined, yandex: success}, [lens, yandex], yandex),
            ("search_image_lens", {lens: 100}, {yandex: success}, [yandex], yandex),
            ("search_image_lens", {}, {lens: empty, yandex: empty}, [lens, yandex], None),
            ("search_image_bing", {}, {bing: success}, [bing], bing),
            ("search_image_bing", {}, {bing: declined}, [bing], None),
            ("search_image_bing", {yandex: 100, lens: 100}, {bing: success}, [bing], bing),
            ("search_image_tineye", {}, {tineye: success}, [tineye], tineye),
            ("search_image_tineye", {}, {tineye: declined}, [tineye], None),
            ("search_image_tineye", {tineye: 100}, {}, [], None),
        )
        handler = object.__new__(photo.PhotoSearch)
        for tool, cooldown, replies, dispatched, answer in scenarios:
            with self.subTest(tool=tool, cooldown=cooldown, replies=replies), \
                    mock.patch.object(photo, "time") as clock, mock.patch.object(photo, "upload") as send:
                handler.server = mock.Mock(ready=0, cooldown=dict(cooldown), browser="http://browser:9223")
                clock.monotonic.return_value = 10
                send.side_effect = lambda name, *rest: replies[name]
                result = handler.query(tool, args)
                self.assertEqual([call.args[0] for call in send.call_args_list], dispatched)
                for call in send.call_args_list:
                    self.assertEqual(call.args[1:], ("image/png", image, 10 + photo.TIMEOUTS[call.args[0]], "http://browser:9223"))
                if answer:
                    self.assertEqual((result["provider"], result["results"]), (answer, success[1]))
                else:
                    self.assertEqual(result["results"], [])
                    self.assertEqual(result["warning"], "; ".join(name + " - " + status for name, status in result["attempts"].items()))
                self.assertEqual(list(result["attempts"]), [name for name in photo.ROUTES[tool] if name in dispatched or name in cooldown])
                for name in photo.ROUTES[tool]:
                    self.assertEqual(handler.server.cooldown.get(name), 7210 if replies.get(name) is declined else cooldown.get(name))

    def test_photo_route_ends_before_chat_gives_up(self):
        # Chat writes off a tool call after its request timeout, so every route, with the tab grace and the margin before an upload's process is ended, must end before it.
        self.assertLess(photo.ROUTE + photo.REAP + 2, chat_tools._TIMEOUT)
        # The parent outwaits the child's tab grace.
        with mock.patch.object(photo.subprocess, "run", side_effect=photo.subprocess.TimeoutExpired("upload", 0)) as run:
            self.assertEqual(photo.upload("Google Lens", "image/png", b"x", time.monotonic() + 5), ("Timed out.", []))
        self.assertGreater(run.call_args.kwargs["timeout"], 5 + photo.GRACE)
        for tool, order in photo.ROUTES.items():
            self.assertLessEqual(sum(photo.TIMEOUTS[name] for name in order) + photo.GRACE, photo.ROUTE, tool)
        # A slow first provider leaves the second only the rest of the route.
        image = photo.synthetic_png()
        args = {"image": "data:image/png;base64," + base64.b64encode(image).decode()}
        handler = object.__new__(photo.PhotoSearch)
        handler.server = mock.Mock(ready=0, cooldown={}, browser="http://browser:9223")
        with mock.patch.object(photo, "time") as clock, mock.patch.object(photo, "upload") as send:
            clock.monotonic.side_effect = [10, 10, 10 + photo.ROUTE - photo.GRACE - 3]
            send.return_value = "No visual matches returned.", []
            handler.query("search_image_lens", args)
        self.assertEqual([call.args[3] for call in send.call_args_list],
                         [10 + photo.TIMEOUTS["Google Lens"], 10 + photo.ROUTE - photo.GRACE])

    def test_lens_in_the_browser(self):
        image = photo.synthetic_png() + bytes(70000)
        self.assertEqual([photo.challenge(u) for u in ("https://shop.test/sorry/index", "https://shop.test/turing/x", "https://www.google.de/sorry/index", "https://www.bing.com/turing/captcha/challenge")],
                         [False, False, True, True])
        links = [["https://www.google.com/url?q=https://shop.test/ram&sa=U", "Samsung 32GB RDIMM\nshop.test\n$45"],
                 ["https://shop.test/ram", "Duplicate"], ["javascript:bad()", "Script"],
                 ["https://lens.google.com/other", "Provider"], ["https://encrypted-tbn0.gstatic.com/x", "Thumbnail"],
                 ["https://other.test/a b", "Space"], "not a row", ["https://other.test/b", 7]]
        for page, status, rows in (
                (dict(links=links), "Candidates found.",
                 [{"title": "Samsung 32GB RDIMM", "url": "https://shop.test/ram", "domain": "shop.test", "snippet": "shop.test $45"}]),
                (dict(consent=True, start="https://consent.google.com/ml?continue=x"), "No visual matches returned.", []),
                (dict(start="https://consent.google.com/ml?continue=x"), "Google asked for a consent the browser could not decline.", []),
                (dict(start="https://www.google.com/sorry/index"), photo.DECLINED, []),
                (dict(after="https://www.google.com/sorry/index?continue=x"), photo.DECLINED, []),
                (dict(late="https://www.google.com/sorry/index?continue=x", links=links), photo.DECLINED, []),
                (dict(moves="https://www.google.com/sorry/index?continue=x", links=links), photo.DECLINED, []),
                (dict(moves="https://www.google.com/sorry?continue=x", broken=True, links=links), photo.DECLINED, []),
                (dict(broken=True, links=links), "Google Lens results could not be read.", []),
                (dict(after="https://www.google.com/webhp"), "Google Lens returned no results page.", [])):
            with self.subTest(page=page), browser(**page) as (server, url), mock.patch.object(photo.time, "sleep"):
                deadline = time.monotonic() + (5 if status != "Google Lens returned no results page." else 0.5)
                self.assertEqual(photo.lens_matches(url, "image/png", image, deadline), (status, rows))
                self.assertEqual(set(server.hosts), {"localhost"})
                self.assertEqual(server.methods[:3], ["Target.createTarget", "Target.attachToTarget", "Page.navigate"])
                self.assertEqual(server.methods[-1], "Target.closeTarget")
                self.assertNotIn("Target.createBrowserContext", server.methods)
                self.assertEqual(server.pongs, 1)
                uploads = server.page["uploads"]
                if status in ("Candidates found.", "No visual matches returned.", "Google Lens returned no results page.",
                              "Google Lens results could not be read.") or page.keys() & {"after", "late", "moves"}:
                    self.assertEqual(len(uploads), 1)
                    mime, name, data, action = uploads[0]
                    self.assertEqual((mime, name, data), ("image/png", "photo.png", image))
                    self.assertTrue(action.startswith(photo.LENS_UPLOAD + "&st="))
                else:
                    self.assertEqual(uploads, [])
        # A search that runs out of time stops scrolling at its deadline and still closes its tab within the grace.
        with browser(slow=photo.GRACE / 2) as (server, url):
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                photo.lens_matches(url, "image/png", image, started + 1.2)
            self.assertLess(time.monotonic() - started, 1.2 + photo.GRACE)
            self.assertLess(server.page.get("scrolls", 0), 4)
            self.assertEqual(server.methods[-1], "Target.closeTarget")
        # No browser service listening: the attempt fails and the caller moves on to the next provider.
        closed = socket.socket()
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
        closed.close()
        with self.assertRaises(OSError):
            photo.lens_matches(f"http://127.0.0.1:{port}", "image/png", image, time.monotonic() + 1)

    def test_upload_pages_in_the_browser(self):
        # Rows the page scripts read from one live upload of a memory module photo to each engine, and the results address it led to.
        recorded = json.loads((Path(__file__).parent / "test_photo_rows.json").read_text())
        image = photo.synthetic_png()
        for name, fixture, count, first in (
                ("Bing Visual Search", recorded["bing"], 6,
                 {"title": "16GB Samsung 16GB PC3-12800 DDR3-1600MHz ECC Registered CL11 240-Pin ...", "domain": "www.amazon.com.au",
                  "url": "https://www.amazon.com.au/Samsung-PC3-12800-DDR3-1600MHz-Registered-M393B2G70BH0-YK0/dp/B00DIWIHE8"}),
                ("TinEye", recorded["tineye"], 5,
                 {"title": "ebay.ca", "url": "https://www.ebay.ca/itm/325559614217", "domain": "www.ebay.ca",
                  "snippet": "Filename: s-l500.jpg-500 x 500, 29.5 kB"})):
            engine = photo.PAGES[name]
            results = dict(after=fixture["url"], rows=fixture["rows"])
            for page, status, uploads in (
                    (results, "Candidates found.", 1),
                    (dict(results, rows=[["https://www.bing.com/ck/a?u=a1!", "Broken"], ["https://tineye.com/x", "Own"]]),
                     "No visual matches returned.", 1),
                    (dict(start=CHALLENGE), photo.DECLINED, 0),
                    (dict(after=CHALLENGE), photo.DECLINED, 1),
                    (dict(results, moves=CHALLENGE), photo.DECLINED, 1),
                    (dict(after="https://www.bing.com/turing/captcha/challenge?q=x"), photo.DECLINED, 1),
                    (dict(ready=False), name + " did not offer its upload.", 0),
                    (dict(input=False), name + " did not offer its upload.", 0),
                    (dict(after=engine["home"]), name + " returned no results page.", 1)):
                with self.subTest(name=name, page=page), browser(**dict(dict(start=engine["home"]), **page)) as (server, url), \
                        mock.patch.object(photo.time, "sleep"):
                    status_found, rows = photo.page_matches(name, url, "image/png", image, time.monotonic() + 1)
                    self.assertEqual(status_found, status)
                    if rows:
                        self.assertEqual((len(rows), rows[0]), (count, first))
                    # The tab opens in a fresh context whose way out is the proxy that refuses Google, before the engine's own upload page.
                    self.assertEqual(server.methods[:5], ["Target.createBrowserContext", "Browser.setDownloadBehavior", "Target.createTarget",
                                                          "Target.attachToTarget", "Page.navigate"])
                    self.assertEqual(server.messages[0]["params"], dict(disposeOnDetach=True, proxyServer=photo.PAGE_PROXY,
                                                                        proxyBypassList="<-loopback>"))
                    self.assertEqual(server.messages[2]["params"], dict(url="about:blank", browserContextId="context"))
                    self.assertEqual(server.messages[4]["params"]["url"], engine["home"])
                    self.assertEqual(server.methods[-2:], ["Target.closeTarget", "Target.disposeBrowserContext"])
                    self.assertEqual(server.page["uploads"], [("image/png", "photo.png", image, engine["input"])] * uploads)
        self.assertIn("setlang=en", photo.PAGES["Bing Visual Search"]["home"])
        self.assertEqual(photo.bing_target("https://www.bing.com/ck/a?p=x&u=a1aHR0cHM6Ly9zaG9wLnRlc3QvYQ&ntb=1"), "https://shop.test/a")
        for address in ("https://www.bing.com/ck/a?u=xyz", "https://www.bing.com/ck/a?u=a1%FF%FE", "https://www.bing.com/ck/a"):
            self.assertEqual(photo.bing_target(address), "")
        self.assertEqual(photo.bing_target("https://shop.test/b"), "https://shop.test/b")
        self.assertFalse(photo.tineye_results("https://tineye.com/search"))

    def test_upload_pages_reach_no_google_host_in_a_real_browser(self):
        """A page's redirect, cross-site frame, worker and service worker in the tab's context reach Google's hosts only as refusals of the proxy."""
        seen, refused, resolved = [], [], []
        hosts = {"www.google.com", "accounts.google.com", "www.gstatic.com", "i.ytimg.com", "www.google.co.uk", "www.googletagmanager.com",
                 "www.recaptcha.net"}

        class Site(BaseHTTPRequestHandler):
            # Every name leads here, so a request the proxy let through to a Google host would be seen.
            def log_message(self, *args):
                pass

            def do_GET(self):
                host = self.headers.get("Host", "").rpartition(":")[0]
                seen.append((host, self.path))
                port = self.server.server_port
                # The upload input appears only after the frame, the worker, the service worker and the page's own fetch have finished.
                pages = {
                    "/home": f"""<iframe src="http://frame.test:{port}/frame"></iframe><iframe src="http://accounts.google.com:{port}/frame"></iframe>
                        <img src="http://www.gstatic.com:{port}/image"><script>let left = 4;
                        const done = () => --left || document.body.insertAdjacentHTML('beforeend', '<input type=file id=photo>');
                        document.addEventListener('change', () => location = '/redirect');
                        onmessage = done; new Worker('/worker.js').onmessage = done;
                        navigator.serviceWorker.register('/service.js'); navigator.serviceWorker.ready.then(done);
                        fetch('/search?q=google+pixel').then(done);</script>""",
                    "/frame": f"""<script>const image = new Image(); image.src = 'http://i.ytimg.com:{port}/image';
                        new Promise(r => image.onerror = image.onload = r)
                        .then(() => fetch('http://www.google.co.uk:{port}/frame-fetch').catch(() => {{}}))
                        .then(() => fetch('/frame-ran')).then(() => parent.postMessage('ran', '*'));</script>""",
                    "/worker.js": f"fetch('http://www.googletagmanager.com:{port}/worker').catch(() => {{}}).then(() => postMessage('ran'));",
                    "/service.js": f"self.addEventListener('install', e => e.waitUntil(fetch('http://www.recaptcha.net:{port}/service')"
                                   ".catch(() => {}).then(() => fetch('/service-ran'))));"}
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", f"http://www.google.com:{port}/landing")
                    self.end_headers()
                    return
                body = pages.get(self.path, "").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/javascript" if self.path.endswith(".js") else "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def google(host):
            if not proxy.google(host):
                return False
            refused.append(host)
            return True

        with serve(Site) as (_, site), page_proxy(refused=google) as address:
            port = urlsplit(site).port
            home = f"http://engine.test:{port}"
            endpoint = real_browser(self, "--disable-background-networking", "--disable-features=HttpsUpgrades",
                                    f"--unsafely-treat-insecure-origin-as-secure={home}")
            # The fixture ends on the browser's error page for the refused redirect, its results page here.
            engine = dict(home=home + "/home", input="#photo", results=lambda url: url.startswith("chrome-error:"), rows="[]",
                          target=lambda url: url)
            # The proxy looks up every host it connects to, which this records.
            with mock.patch.object(proxy, "resolve", lambda host, p: resolved.append(host) or ["127.0.0.1"]), \
                    mock.patch.object(proxy, "PORTS", (port, 443)), mock.patch.object(proxy, "answered", lambda probe: False), \
                    mock.patch.dict(photo.PAGES, {"Fixture": engine}), mock.patch.object(photo, "PAGE_PROXY", "http://%s:%d" % address):
                # The page offers its upload once its service worker is active, which a loaded machine reaches only after many seconds.
                # The test waits on that and on the refused redirect, and its deadline only bounds a hang.
                status, rows = photo.page_matches("Fixture", endpoint, "image/png", photo.synthetic_png(), time.monotonic() + 60)
        self.assertEqual((status, rows), ("No visual matches returned.", []))
        # Each path ran: the page, its frame, worker and service worker, the pick's redirect and a query that names Google.
        for request in (("engine.test", "/home"), ("frame.test", "/frame"), ("frame.test", "/frame-ran"), ("engine.test", "/worker.js"),
                        ("engine.test", "/service-ran"), ("engine.test", "/search?q=google+pixel"), ("engine.test", "/redirect")):
            self.assertIn(request, seen)
        self.assertEqual((set(resolved) & hosts, [request for request in seen if request[0] in hosts]), (set(), []))
        self.assertLessEqual(hosts, set(refused))

    def test_proxy_refuses_google_hosts(self):
        for host in ("google.com", "www.google.com", "lens.google.com", "www.google.co.uk", "WWW.GOOGLE.DE.", "googletagmanager.com",
                     "www.googleapis.com", "lh3.googleusercontent.com", "www.gstatic.com", "stats.g.doubleclick.net", "www.recaptcha.net",
                     "www.youtube.com", "i.ytimg.com", "s0.2mdn.net", "app-measurement.com", "cdn.ampproject.org", "3p.ampproject.net",
                     "r1.gvt1.com", "beacons.gvt2.com", "edgedl.gvt3.com", "pki.goog", "example-com.translate.goog", "blog.google", "youtu.be",
                     "goo.gl", "g.co", "maps.google.com.au", "www.google.cat", "news.google.com.vn", "pagead2.googlesyndication.com",
                     "www.googleadservices.com", "yt3.ggpht.com", "www.withgoogle.com"):
            self.assertTrue(proxy.google(host), host)
        # Only names are refused: a name that merely contains a Google one, or an IP address, is not.
        for host in ("www.bing.com", "tineye.com", "th.bing.com", "notgoogle.com", "gstatic.com.example", "example.com", "google.example.com",
                     "goog.le", "142.250.80.4", "[2607:f8b0:4004:c1b::65]"):
            self.assertFalse(proxy.google(host), host)
        with page_proxy(refused=proxy.google) as address, mock.patch.object(proxy, "connect") as opened:
            self.assertEqual(through(address, b"CONNECT www.google.com:443 HTTP/1.1\r\n\r\n"), proxy.REFUSED)
            self.assertTrue(dropped(address, b"GET http://www.gstatic.com/ HTTP/1.1\r\nHost: www.gstatic.com\r\n\r\n"))
            opened.assert_not_called()

    def test_proxy_lets_an_address_through_that_does_not_answer_a_knock(self):
        """A knock that gets no answer within its wait and one at a closed port both count as unanswered, and one a machine takes as answered."""
        silent, other = socket.socketpair()
        with silent, other:
            # A full connection is not writable, as one nobody answers yet.
            silent.setblocking(False)
            with contextlib.suppress(BlockingIOError):
                while True:
                    silent.send(bytes(65536))
            start = time.monotonic()
            self.assertFalse(proxy.answered(silent))
            self.assertLess(time.monotonic() - start, 5)
        with socket.socket() as closed:
            closed.bind(("127.0.0.1", 0))
            with proxy.knock("127.0.0.1", closed.getsockname()[1]) as probe:
                self.assertFalse(proxy.answered(probe))
        with socket.socket() as unsent:
            self.assertFalse(proxy.answered(unsent))
        with socket.create_server(("127.0.0.1", 0)) as service, proxy.knock("127.0.0.1", service.getsockname()[1]) as probe:
            self.assertTrue(proxy.answered(probe))

    def test_proxy_tells_each_near_address_once(self):
        """A refused address is told once, and a network where every address is near once more; one address further off is no such network."""
        addresses = [f"198.51.100.{i}" for i in range(1, proxy.ALL_NEAR + 3)]
        for further in (False, True):
            told = io.StringIO()
            near = proxy.Neighbours()
            if further:
                near.passed()
            with contextlib.redirect_stderr(told):
                for address in addresses + addresses:
                    near.refuse(address)
            lines = told.getvalue().splitlines()
            self.assertEqual(sum("answers for every address" in line for line in lines), 0 if further else 1, lines)
            self.assertEqual(len(lines), len(addresses) if further else proxy.ALL_NEAR + 1, lines)
            for address in addresses if further else addresses[:proxy.ALL_NEAR]:
                self.assertEqual(sum(f"refused {address}," in line for line in lines), 1, lines)

    def test_proxy_refuses_the_host_s_own_address(self):
        """An address that counts as public but is this machine's own, here loopback, is refused for a tunnel and a plain request, and the service there gets no byte."""
        with socket.create_server(("127.0.0.1", 0)) as service, page_proxy() as address:
            port = service.getsockname()[1]
            with mock.patch.object(proxy, "resolve", lambda host, p: ["127.0.0.1"]), mock.patch.object(proxy, "PORTS", (port,)), \
                    mock.patch.object(proxy, "neighbours", proxy.Neighbours()), contextlib.redirect_stderr(io.StringIO()) as told:
                got = []

                def answer():
                    with contextlib.suppress(OSError):
                        while True:
                            client = service.accept()[0]
                            with client, contextlib.suppress(OSError):
                                client.settimeout(1)
                                got.append(client.recv(100))

                threading.Thread(target=answer, daemon=True).start()
                name = f"host.test:{port}".encode()
                self.assertEqual(through(address, b"CONNECT " + name + b" HTTP/1.1\r\n\r\n"), proxy.REFUSED)
                self.assertTrue(dropped(address, b"GET http://" + name + b"/ HTTP/1.1\r\nHost: " + name + b"\r\n\r\n"))
                self.assertFalse(any(got), got)
                self.assertEqual(told.getvalue().count("refused 127.0.0.1,"), 1, told.getvalue())

    def test_discovery_during_photo_search(self):
        with serve(photo.PhotoSearch) as (server, url):
            server.authorization = b"Bearer test"
            server.busy = threading.Lock()
            server.browser = ""
            with server.busy:
                for method in ("initialize", "tools/list"):
                    body = json.dumps(dict(jsonrpc="2.0", id=1, method=method)).encode()
                    req = Request(url + "/mcp", body, {"Authorization": "Bearer test", "Content-Type": "application/json"})
                    with urlopen(req, timeout=3) as response:
                        self.assertIn("result", json.load(response))
                params = dict(name="search_image_yandex", arguments={"image": "busy"})
                data = json.dumps(dict(jsonrpc="2.0", id=2, method="tools/call", params=params)).encode()
                headers = {"Authorization": "Bearer test", "Content-Type": "application/json"}
                with urlopen(Request(url + "/mcp", data, headers), timeout=3) as response:
                    self.assertTrue(json.load(response)["result"]["isError"])
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(url + "/mcp", data + b" " * search.Handler.limit, headers), timeout=3)
                self.assertEqual(error.exception.code, 503)

    def test_upload_to_the_chosen_providers_only(self):
        calls = []

        class Reply:
            headers = mock.Mock()
            headers.get_content_type.return_value = "text/html"

            def __init__(self, host, timeout):
                self.host = host
                self.status = 429

            def request(self, method, path, body, headers):
                calls.append((self.host, method, body, headers))

            def getresponse(self):
                return contextlib.nullcontext(self)

            def close(self):
                pass

        links = [["https://site.test/a", "Chair"], ["https://google.com/login", "Sign in"]]
        with serve(photo.PhotoSearch) as (server, url), tempfile.TemporaryDirectory() as tmp, \
                browser(links=links) as (lens, browser_url), \
                mock.patch.object(photo, "upload", photo.search_provider), \
                mock.patch.object(photo, "HTTPSConnection", Reply), mock.patch.object(photo.time, "sleep"):
            server.authorization = b"Bearer photo-secret"
            server.busy = threading.RLock()
            server.ready = 0
            server.cooldown = {}
            server.browser = browser_url
            cfg = Path(tmp) / "config.json"
            cfg.write_text(json.dumps({"servers": [{"name": "photos", "photo_search": True, "url": url + "/mcp",
                            "headers": {"Authorization": "Bearer photo-secret"}, "approval": True}]}))
            registry = ToolRegistry(cfg)
            google, yandex, bing, tineye = registry.list_tools()
            # Turning photo search on is the consent, so even a connection that asks for approval does not ask again.
            self.assertFalse(google["approval"] or yandex["approval"] or bing["approval"] or tineye["approval"])
            self.assertEqual((google["photo_provider"], google["photo_recipients"]), ("Google Lens", ["Google Lens", "Yandex Images"]))
            self.assertEqual((yandex["photo_provider"], yandex["photo_recipients"]), ("Yandex Images", ["Yandex Images"]))
            self.assertEqual((bing["photo_provider"], bing["photo_recipients"]), ("Bing Visual Search", ["Bing Visual Search"]))
            self.assertEqual((tineye["photo_provider"], tineye["photo_recipients"]), ("TinEye", ["TinEye"]))

            def send(args, entry=google):
                return registry.call_tool(entry["name"], args)

            with self.assertRaises(HTTPError) as err:
                urlopen(Request(url + "/mcp", b"{}"), timeout=3)
            self.assertEqual(err.exception.code, 403)
            header = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", bytes.fromhex("00000001 00000001 08 02 000000"))
            pixels = chunk(b"IDAT", zlib.compress(b"\x00\x01\x02\x03"))
            raw = header + pixels + chunk(b"IEND")
            gps = b"GPS-54.3"
            private = header + chunk(b"eXIf", gps + bytes(18000)) + pixels
            for name in (b"tEXt", b"zTXt", b"iTXt", b"tIME", b"iCCP"):
                private += chunk(name, gps)
            image = "data:image/png;base64," + base64.b64encode(private + chunk(b"IEND") + gps).decode()
            for args in ({"image": "https://site.test"}, {"image": "data:image/png;base64,QQ=="},
                         {"image": image, "url": "http://other.test"}):
                self.assertTrue(send(args)["isError"])
            self.assertFalse(calls or lens.page["uploads"])
            refused = json.loads(send({"image": image}, yandex)["content"][0]["text"])
            self.assertEqual(refused["results"], [])
            self.assertIn("declined", refused["warning"])
            self.assertEqual([(host, method, body) for host, method, body, _ in calls], [("yandex.com", "POST", raw)])
            self.assertNotIn("Authorization", calls[0][3])
            self.assertFalse(lens.page["uploads"])
            server.ready = 0
            response = send({"image": image})
            data = json.loads(response["content"][0]["text"])
            self.assertEqual((data["provider"], data["results"]),
                             ("Google Lens", [{"url": "https://site.test/a", "title": "Chair", "domain": "site.test"}]))
            self.assertNotIn(image, str(response))
            self.assertEqual([upload[2] for upload in lens.page["uploads"]], [raw])
            self.assertEqual(len(calls), 1)
            self.assertIn("20 seconds", str(send({"image": image})))
            self.assertEqual(len(lens.page["uploads"]), 1)
            # Lens moves to its verification page while its links are read: it cools down, and the fallback is already cooling down.
            server.ready = 0
            lens.page["moves"] = "https://www.google.com/sorry/index"
            data = json.loads(send({"image": image})["content"][0]["text"])
            self.assertEqual(data["attempts"], {"Google Lens": photo.DECLINED, "Yandex Images": "Provider temporarily unavailable."})
            self.assertEqual((len(lens.page["uploads"]), len(calls)), (2, 1))
            server.ready = 0
            self.assertIn("temporarily unavailable", send({"image": image})["content"][0]["text"])
            self.assertEqual((len(lens.page["uploads"]), len(calls)), (2, 1))
            for bad in (private, raw[:-1], header + b"\xff" * 12, header + chunk(b"IEND")):
                self.assertTrue(send({"image": "data:image/png;base64," + base64.b64encode(bad).decode()}).get("isError"))
            self.assertEqual((len(lens.page["uploads"]), len(calls)), (2, 1))
        # Without the browser service only Yandex Images is offered.
        with serve(photo.PhotoSearch) as (server, url):
            server.authorization, server.browser = b"Bearer test", ""
            body = json.dumps(dict(jsonrpc="2.0", id=1, method="tools/list")).encode()
            with urlopen(Request(url + "/mcp", body, {"Authorization": "Bearer test", "Content-Type": "application/json"}), timeout=3) as reply:
                tools = json.load(reply)["result"]["tools"]
            self.assertEqual([(t["name"], t["_meta"]["llmx.chat/photoRecipients"]) for t in tools],
                             [("search_image_yandex", ["Yandex Images"])])


class SearchTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.provider, endpoint = stack.enter_context(serve(Provider))
        self.provider.calls = []
        server, url = stack.enter_context(serve(search.Handler))
        server.endpoint = endpoint + "/search"
        server.authorization = b"Bearer test-key"
        self.url = url + "/mcp"
        cfg = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "tools.json"
        cfg.write_text(json.dumps({"servers": [{"name": "search", "label": "Search", "url": self.url,
                        "headers": {"Authorization": "Bearer test-key"}, "approval": True}]}))
        self.registry = ToolRegistry(cfg)

    def test_search(self):
        tools = self.registry.list_tools()
        self.assertEqual(len(tools), 3)
        rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        with urlopen(Request(self.url, json.dumps(rpc).encode(), headers={
                "Content-Type": "application/json", "Authorization": "Bearer test-key"}), timeout=3) as response:
            entries = json.load(response)["result"]["tools"]
        self.assertEqual(len(entries), 3)
        for entry in entries:
            self.assertEqual(entry["annotations"], {"readOnlyHint": True, "openWorldHint": True})
        self.assertNotIn("test-key", json.dumps(tools))
        for tool in tools:
            self.assertTrue(tool["approval"])
            name = tool["name"]
            method = name.split("__")[-1]
            field = {"search_web": "results", "search_images": "images", "search_videos": "videos"}[method]
            result = self.registry.call_tool(name, {"query": " a & b ", "max_results": 30})
            data = json.loads(result["content"][0]["text"])
            self.assertEqual(data["count"], 20)
            rows = data[field]
            self.assertEqual([x["title"] for x in rows], [f"Item {i}" for i in range(20)])
            if field == "images":
                self.assertEqual(rows[0]["image_url"], "https://thumb.test/0")
                self.assertEqual(rows[1]["image_url"], "https://image.test/1")
                self.assertEqual(rows[1]["source_url"], "https://page.test/1")
                # The fields Chat's imageResultRow reads (tools/chat_ui/app.js).
                self.assertLessEqual({"title", "image_url", "thumbnail_url", "source_url"}, set(rows[1]))
                self.assertEqual(rows[1]["thumbnail_url"], "https://thumb.test/1")
            elif field == "videos":
                self.assertEqual(rows[0]["thumbnail"], "https://thumb.test/0")
                self.assertEqual(rows[0]["duration"], "42")
            else:
                self.assertEqual(rows[0]["snippet"], "Summary")
            path, auth = self.provider.calls[-1]
            self.assertIsNone(auth)
            self.assertEqual(parse_qs(urlsplit(path).query),
                             {"q": ["a & b"], "categories": [search.TOOLS[method][0]], "format": ["json"]})

    def test_empty_and_incomplete(self):
        tool = next(t["name"] for t in self.registry.list_tools() if t["name"].endswith("__search_web"))
        for query in ("empty", "timeout", "partial"):
            result = self.registry.call_tool(tool, {"query": query})
            data = json.loads(result["content"][0]["text"])
            self.assertEqual(data["count"], 10 if query == "partial" else 0)
            self.assertEqual("warning" in data, query != "empty")

    def test_denials(self):
        for headers in ({}, {"Authorization": "Bearer wrong"},
                        {"Authorization": "Bearer test-key", "Origin": "https://site.test"}):
            with self.assertRaises(HTTPError) as err:
                urlopen(Request(self.url, b"{}", headers), timeout=3)
            self.assertEqual(err.exception.code, 403)
        tool = self.registry.list_tools()[0]["name"]
        for args in ({"query": ""}, {"query": "x", "url": "https://ignored.test"}, {"query": "x", "max_results": True}):
            self.assertTrue(self.registry.call_tool(tool, args)["isError"])
        self.assertEqual(self.provider.calls, [])
        self.assertTrue(self.registry.call_tool(tool, {"query": "redirect"})["isError"])
        self.assertEqual(len(self.provider.calls), 1)


    def rpc(self, payload, content_type="application/json", path="/mcp"):
        request = Request(self.url.replace("/mcp", path), json.dumps(payload).encode(), headers={
            "Content-Type": content_type, "Authorization": "Bearer test-key"})
        try:
            with urlopen(request, timeout=3) as response:
                body = response.read()
                return response.status, json.loads(body) if body else None
        except HTTPError as err:
            err.close()
            return err.code, None

    def test_protocol(self):
        status, reply = self.rpc({"jsonrpc": "2.0", "id": 7, "method": "initialize",
                                  "params": {"protocolVersion": "2025-06-18", "capabilities": {}}})
        self.assertEqual(status, 200)
        self.assertEqual(reply["id"], 7)
        self.assertEqual(reply["result"]["protocolVersion"], "2025-06-18")
        self.assertIn("tools", reply["result"]["capabilities"])
        self.assertEqual(self.rpc({"jsonrpc": "2.0", "method": "notifications/initialized"}), (202, None))
        status, reply = self.rpc({"jsonrpc": "2.0", "id": 8, "method": "resources/list"})
        self.assertEqual(reply["error"]["code"], -32601)
        for params in ({"name": "search_maps", "arguments": {"query": "x"}}, {"name": "search_web"}):
            status, reply = self.rpc({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": params})
            self.assertEqual((status, reply["id"], reply["error"]["code"]), (200, 9, -32602))
        self.assertEqual(self.rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, "text/plain")[0], 415)
        self.assertEqual(self.rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, path="/other")[0], 404)
        self.assertEqual(self.rpc(["not", "a", "request"])[0], 400)
        self.assertEqual(self.provider.calls, [])

    def test_provider_failures(self):
        tools = {t["name"].split("__")[-1]: t["name"] for t in self.registry.list_tools()}
        timeout, search.TIMEOUT = search.TIMEOUT, 0.1
        self.addCleanup(setattr, search, "TIMEOUT", timeout)
        for query in ("failure", "garbage", "slow"):
            for method in ("search_web", "search_images"):
                started = time.monotonic()
                result = self.registry.call_tool(tools[method], {"query": query})
                self.assertTrue(result["isError"], (query, method))
                self.assertIn("Search failed", result["content"][0]["text"])
                self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(len(self.provider.calls), 6)


class Upstream(BaseHTTPRequestHandler):
    """A web site behind the page proxy, which echoes the request it got."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"path": self.path, "headers": dict(self.headers)}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextlib.contextmanager
def page_proxy(browser="", refused=None):
    with proxy.Server(("127.0.0.1", 0), browser, refused) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            worker.join()


def through(address, request):
    """What the proxy answers a raw request, read until it closes."""
    with socket.create_connection(address, timeout=5) as client:
        client.sendall(request)
        answer = b""
        while chunk := client.recv(65536):
            answer += chunk
        return answer


def dropped(address, request):
    """Whether the proxy closes with no byte of an answer; a system may report a close over unread bytes as an abort or a reset."""
    with socket.create_connection(address, timeout=5) as client:
        try:
            client.sendall(request)
            return client.recv(65536) == b""
        except (ConnectionAbortedError, ConnectionResetError):
            return True


def lan(*octets):
    """A private IPv4 address, written as its parts."""
    return ".".join(map(str, octets))


class ReaderTests(unittest.TestCase):
    """read_page and the proxy that is its browser's only way out."""

    def test_a_dropped_connection_is_an_end_an_abort_or_a_reset_without_a_byte(self):
        def ends(answer, linger):
            with socket.create_server(("127.0.0.1", 0)) as server:
                def serve():
                    peer, _ = server.accept()
                    with peer:
                        peer.recv(65536)
                        if answer:
                            peer.sendall(answer)
                        if linger:
                            peer.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
                worker = threading.Thread(target=serve)
                worker.start()
                try:
                    return dropped(server.getsockname(), b"CONNECT example.com:443 HTTP/1.1\r\n\r\n")
                finally:
                    worker.join()

        reset = struct.pack("hh" if os.name == "nt" else "ii", 1, 0)
        self.assertTrue(ends(b"", b""))
        self.assertTrue(ends(b"", reset))
        self.assertFalse(ends(proxy.REFUSED, b""))

    def test_page_addresses(self):
        for url in ("https://example.com/a?b=1", "http://example.com:80/", "https://8.8.8.8/", "https://[2606:4700::1111]/",
                    "https://8.8.8.8./", "https://134744072/", "https://0x8.0x8.0x8.0x8/", "https://www.example.com/",
                    "https://xn--bcher-kva.example/", "https://b\u00fccher.example/", "https://123.example/"):
            self.assertEqual(search.page_url_error(url), "", url)
        for url in ("ftp://example.com/", "https://user:pw@example.com/", "https://example.com:8443/", "file:///etc/passwd",
                    "http://127.0.0.1/", "http://169.254.169.254/latest/", "http://" + lan(10, 0, 0, 1) + "/", "http://" + lan(192, 168, 1, 1) + "/",
                    "http://[::1]/", "http://[::ffff:127.0.0.1]/", "http://[64:ff9b::a00:1]/", "http://0.0.0.0/",
                    "http://localhost/", "http://router.lan/", "http://printer.local/", "http://intranet/",
                    "http://host.docker.internal/", "https://example.com/a b", "https://example.com\\@" + lan(10, 0, 0, 1) + "/", 5, "",
                    # The short, octal, hex and whole-number forms of loopback, private and link-local addresses, and hosts no browser reads.
                    "http://127.1/", "http://0x7f.1/", "http://0X7F.0.0.1/", "http://0177.0.0.1/", "http://2130706433/", "http://0x7f000001/",
                    "http://127.0.1/", "http://0/", "http://10.1/", "http://0xa9fea9fe/", "http://169.254.43518/", "http://127.1./",
                    "http://%31%32%37.1/", "http://\uff11\uff12\uff17.\uff11/", "http://1.2.3.4.5/", "http://999.1/", "http://0x/",
                    "http://08.1/", "http://4294967296/", "http://example.0x10/", "http://127.0%58/", "http://foo.%4c%4f%43%41%4c/",
                    "http://[::127.0.0.1]/", "http://[fec0::1]/", "http://[5f00::1]/", "http://[3fff::1]/", "http://[2001:db8::1]/"):
            self.assertNotEqual(search.page_url_error(url), "", url)
        for address in ("8.8.8.8", "1.1.1.1", "2606:4700::1111", "2a00:1450:4001:80b::200e", "2001:4860:4860::8888"):
            self.assertTrue(search.public_address(address), address)
        refused = (
            # IPv4: this network, private, shared, loopback, link-local, documentation, benchmarking, multicast, reserved and broadcast.
            "0.0.0.0", "127.0.0.1", lan(10, 1, 2, 3), lan(172, 16, 0, 1), lan(192, 168, 0, 1), "100.64.0.1", "169.254.1.1", "192.0.0.1",
            "192.0.2.1", "198.18.0.1", "198.51.100.1", "203.0.113.1", "224.0.0.1", "239.255.255.250", "240.0.0.1", "255.255.255.255",
            # IPv6: unspecified, loopback, IPv4-compatible (::/96), IPv4-mapped, NAT64, discard, protocol assignments, Teredo, documentation,
            # 6to4, SRv6 (5f00::/16), documentation (3fff::/20), unique local, site-local (fec0::/10), link-local, multicast and the rest of ::/8.
            "::", "::1", "::127.0.0.1", "::7f00:1", "::8.8.8.8", "::ffff:8.8.8.8", "64:ff9b::808:808", "64:ff9b:1::1", "100::1",
            "2001::1", "2001:0:4136:e378:8000:63bf:3fff:fdd2", "2001:2::1", "2001:db8::1", "2002:808:808::1", "2002:a00:1::",
            "5f00::1", "3fff::1", "3fff:fff::1", "fc00::1", "fd00::1", "fec0::1", "feff::1", "fe80::1", "fe80::1%eth0",
            "2606:4700::1111%eth0", "ff02::1", "ff0e::1", "1::1", "4000::1", "8000::1", "e000::1",
            "not an address", "", None, 5, 134744072)
        for address in refused:
            self.assertFalse(search.public_address(address), address)

    def test_proxy_resolves_once_and_refuses_any_private_address(self):
        answers = {"public.test": ["8.8.8.8"], "mixed.test": ["8.8.8.8", lan(10, 0, 0, 1)], "inside.test": [lan(192, 168, 1, 2)]}
        def lookup(host, port, type=None):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in answers[host]]
        with mock.patch.object(proxy.socket, "getaddrinfo", lookup):
            self.assertEqual(proxy.resolve("public.test", 443), ["8.8.8.8"])
            self.assertEqual(proxy.resolve("mixed.test", 443), [])
            self.assertEqual(proxy.resolve("inside.test", 443), [])
        with mock.patch.object(proxy.socket, "create_connection") as opened:
            self.assertIsNone(proxy.connect("8.8.8.8", 22))
            self.assertIsNone(proxy.connect("127.0.0.1", 443))
            opened.assert_not_called()

    def test_proxy_relays_public_sites_and_closes_on_private_ones(self):
        with serve(Upstream) as (_, site), page_proxy() as address:
            port = urlsplit(site).port
            # The site counts as public here, so the proxy connects to the address it checked.
            real = proxy.resolve
            with mock.patch.object(proxy, "resolve", lambda host, p: ["127.0.0.1"] if host == "site.test" else real(host, p)), \
                    mock.patch.object(proxy, "PORTS", (port, 443)), mock.patch.object(proxy, "answered", lambda probe: False):
                answer = through(address, f"GET http://site.test:{port}/page?x=1 HTTP/1.1\r\nHost: site.test\r\n"
                                          "Proxy-Connection: keep-alive\r\nProxy-Authorization: Basic eA==\r\n\r\n".encode())
                head, _, body = answer.partition(b"\r\n\r\n")
                self.assertTrue(head.startswith(b"HTTP/1.0 200") or head.startswith(b"HTTP/1.1 200"), head)
                echoed = json.loads(body)
                self.assertEqual(echoed["path"], "/page?x=1")
                headers = {k.lower(): v for k, v in echoed["headers"].items()}
                self.assertEqual(headers["connection"], "close")
                self.assertNotIn("proxy-connection", headers)
                self.assertNotIn("proxy-authorization", headers)
                tunnel = through(address, f"CONNECT site.test:{port} HTTP/1.1\r\nHost: site.test\r\n\r\n"
                                          f"GET /tunnel HTTP/1.1\r\nHost: site.test\r\nConnection: close\r\n\r\n".encode())
                self.assertTrue(tunnel.startswith(b"HTTP/1.1 200 Connection established\r\n\r\n"), tunnel[:80])
                self.assertIn(b'"path": "/tunnel"', tunnel)
                # A private address, a redirect's target included, is refused: a tunnel gets 403 and a plain request no answer.
                for host in ("127.0.0.1", "169.254.169.254", lan(10, 0, 0, 1), "localhost"):
                    self.assertEqual(through(address, f"CONNECT {host}:443 HTTP/1.1\r\n\r\n".encode()), proxy.REFUSED, host)
                    self.assertTrue(dropped(address, f"GET http://{host}:{port}/ HTTP/1.1\r\nHost: {host}\r\n\r\n".encode()), host)
                self.assertEqual(through(address, b"CONNECT site.test:22 HTTP/1.1\r\n\r\n"), proxy.REFUSED)
                self.assertTrue(dropped(address, f"GET https://site.test:{port}/ HTTP/1.1\r\n\r\n".encode()))

    def test_proxy_passes_one_plain_request_a_connection(self):
        """A site that keeps its connection open although it is asked to close gets the one request whose address was checked, with its body, and no later byte."""
        got = []

        def site(service):
            while True:
                try:
                    peer = service.accept()[0]
                except OSError:
                    return
                with peer, contextlib.suppress(OSError):
                    peer.settimeout(10)
                    seen = b""
                    got.append(seen)
                    while data := peer.recv(65536):
                        seen += data
                        got[-1] = seen
                        # A form is answered once its body is there, also when its head came alone.
                        if seen.endswith(b"END" if seen.startswith(b"POST") else b"\r\n\r\n"):
                            peer.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")

        with socket.create_server(("127.0.0.1", 0)) as service, page_proxy() as address:
            port = service.getsockname()[1]
            worker = threading.Thread(target=site, args=(service,), daemon=True)
            worker.start()

            def request(host, fields="", method="GET"):
                return f"{method} http://{host}:{port}/{host} HTTP/1.1\r\nHost: {host}\r\n{fields}\r\n".encode()

            def answer(client):
                read = b""
                while not read.endswith(b"\r\n\r\nok"):
                    chunk = client.recv(65536)
                    self.assertTrue(chunk, read)
                    read += chunk

            def ended(client):
                try:
                    return client.recv(65536) == b""
                except (ConnectionAbortedError, ConnectionResetError):
                    return True

            with mock.patch.object(proxy, "resolve", lambda host, p: ["127.0.0.1"]), mock.patch.object(proxy, "PORTS", (port,)), \
                    mock.patch.object(proxy, "answered", lambda probe: False):
                # The second request names another host, whose address nothing has checked.
                with socket.create_connection(address, timeout=5) as client:
                    client.sendall(request("first.test"))
                    answer(client)
                    client.sendall(request("second.test"))
                    self.assertTrue(ended(client))
                # A body goes through whole, also in parts, and nothing behind it.
                with socket.create_connection(address, timeout=5) as client:
                    client.sendall(request("form.test", "Content-Length: 8\r\n", "POST") + b"a=1")
                    time.sleep(0.1)
                    client.sendall(b"&bEND")
                    answer(client)
                    client.sendall(request("second.test"))
                    self.assertTrue(ended(client))
                # The proxy's knock before each connection comes to the site as one without a byte.
                first, form = [seen for seen in got if seen]
                self.assertTrue(form.endswith(b"\r\n\r\na=1&bEND"), form)
                opened = len(got)
                # A second request sent with the first, a body whose length is not told as one number, and a head whose lines a site may split otherwise, are refused before a connection is opened.
                for sent in (request("first.test") + request("second.test"),
                             request("form.test", "Content-Length: 3\r\n", "POST") + b"END" + request("second.test"),
                             request("form.test", "Transfer-Encoding: chunked\r\n", "POST") + b"0\r\n\r\n",
                             request("form.test", "Content-Length: 3\r\nContent-Length: 4\r\n", "POST") + b"END",
                             request("form.test", "Content-Length: +3\r\n", "POST") + b"END",
                             request("form.test", "X: 1\nContent-Length: 3\r\n", "POST") + b"END",
                             request("form.test", "X: 1\r\n Content-Length: 3\r\n", "POST") + b"END",
                             request("first.test", "X: 1\nTransfer-Encoding: chunked\r\n")):
                    self.assertTrue(dropped(address, sent), sent)
                self.assertEqual(len(got), opened, got)
                self.assertNotIn(b"second.test", first + form)

    def test_proxy_serves_its_browser_alone(self):
        with page_proxy("reader.invalid") as address:
            self.assertTrue(dropped(address, b"CONNECT example.com:443 HTTP/1.1\r\n\r\n"))
        with page_proxy("localhost") as address:
            self.assertEqual(through(address, b"CONNECT 127.0.0.1:443 HTTP/1.1\r\n\r\n"), proxy.REFUSED)

    def read(self, url, **page):
        with browser(start=url, **page) as (server, endpoint):
            return search.read_page(endpoint, {"url": url}), server

    def test_read_page_in_a_fresh_context(self):
        text = "Oak chair. " * 2000
        result, server = self.read("https://shop.example.com/chair", extract=dict(
            kind="text/html", title="  Oak\n chair ", url="https://shop.example.com/chair#top", status=200, text=text))
        self.assertEqual(result, dict(url="https://shop.example.com/chair#top", title="Oak chair", text=text[:search.PAGE_TEXT],
                                      truncated=True, instruction=search.PAGE_INSTRUCTION))
        self.assertEqual(server.methods[:3], ["Target.createBrowserContext", "Browser.setDownloadBehavior", "Target.createTarget"])
        self.assertEqual(server.methods[-1], "Target.disposeBrowserContext")
        calls = {m["method"]: m for m in server.messages}
        self.assertEqual(calls["Browser.setDownloadBehavior"]["params"], {"behavior": "deny", "browserContextId": "context"})
        self.assertEqual(calls["Target.createTarget"]["params"]["browserContextId"], "context")
        self.assertEqual(calls["Emulation.setUserAgentOverride"]["params"]["userAgent"], "Mozilla/5.0 Chrome/140.0.0.0 Safari/537.36")
        self.assertEqual(calls["Page.navigate"]["params"]["url"], "https://shop.example.com/chair")
        # Every page script runs in an isolated world of the tab's main frame, one made right before it.
        scripts = [i for i, m in enumerate(server.messages) if m["method"] == "Runtime.evaluate"]
        self.assertTrue(scripts)
        for i in scripts:
            self.assertEqual(server.messages[i]["params"]["contextId"], 7)
            self.assertEqual(server.messages[i - 1]["method"], "Page.createIsolatedWorld")
            self.assertEqual(server.messages[i - 1]["params"]["frameId"], "tab")

    def test_oversized_page_keeps_memory_bounded(self):
        """A browser reply far above PAGE_MESSAGE, in one frame or many, is refused unread, well under the search service's memory limit."""
        compose = (ROOT / "docker/compose.yaml").read_text()
        limit = re.search(r"\n  search:\n(?:    .*\n)*?    mem_limit: (\d+)m\n", compose)
        self.assertIsNotNone(limit)
        for flood in ((1, 32 * 1024 * 1024), (64, 512 * 1024)):
            tracemalloc.start()
            try:
                with browser(start="https://example.com/", flood=flood) as (server, endpoint):
                    with self.assertRaises(OSError):
                        search.read_page(endpoint, {"url": "https://example.com/"})
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 4 * search.PAGE_MESSAGE, flood)
            self.assertLess(peak * 16, int(limit[1]) * 1024 * 1024, flood)

    def test_browser_connection_closes_when_the_first_call_fails(self):
        # A tab or context the browser refuses to make leaves nothing to close but the connection itself.
        real = search.Devtools.close
        for errors, attempt in ((("Target.createTarget",), lambda url: photo.lens_matches(url, "image/png", b"x", time.monotonic() + 5)),
                                (("Target.createBrowserContext",), lambda url: search.read_page(url, {"url": "https://example.com/"}))):
            with browser(errors=errors) as (server, url), mock.patch.object(search.Devtools, "close", autospec=True, side_effect=real) as close:
                with self.assertRaises(ValueError):
                    attempt(url)
                close.assert_called_once()
                self.assertEqual(server.methods, list(errors))

    def test_read_page_refusals_and_warnings(self):
        # A refused address never reaches the browser.
        with browser() as (server, endpoint):
            for url in ("http://169.254.169.254/latest/meta-data/", "http://localhost:9223/json", "file:///etc/passwd"):
                self.assertIn("error", search.read_page(endpoint, {"url": url}))
            self.assertEqual(server.hosts, [])
            for args in ({}, {"url": 5}, {"url": "https://example.com/", "query": "x"}):
                with self.assertRaises(ValueError):
                    search.read_page(endpoint, args)
        result, server = self.read("https://example.com/", refused="net::ERR_TUNNEL_CONNECTION_FAILED")
        self.assertIn("ERR_TUNNEL_CONNECTION_FAILED", result["error"])
        self.assertEqual(server.methods[-1], "Target.disposeBrowserContext")
        # A page that moved to a private address, or the browser's error page, is not read.
        for final in ("http://" + lan(10, 0, 0, 1) + "/admin", "chrome-error://chromewebdata/"):
            result, _ = self.read("https://example.com/", extract=dict(kind="text/html", title="", url=final, status=200, text="secret"))
            self.assertEqual(result, dict(url="https://example.com/", error="The page moved to an address that cannot be read."))
        result, _ = self.read("https://example.com/a.pdf", extract=dict(kind="application/pdf", url="https://example.com/a.pdf"))
        self.assertNotIn("text", result)
        self.assertIn("application/pdf", result["error"])
        result, _ = self.read("https://example.com/gone", extract=dict(kind="text/html", title="Gone", url="https://example.com/gone",
                                                                       status=404, text="Not found"))
        self.assertEqual((result["text"], result["truncated"]), ("Not found", False))
        self.assertIn("HTTP 404", result["warning"])

    def test_read_page_over_mcp(self):
        with browser(start="https://example.com/", extract=dict(kind="text/html", title="Example", url="https://example.com/",
                                                                 status=200, text="Example text")) as (_, endpoint), \
                serve(search.Handler) as (server, url):
            server.endpoint, server.browser, server.authorization = "http://127.0.0.1:9/search", endpoint, b"Bearer test-key"
            server.pages = threading.BoundedSemaphore(1)
            cfg = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tools.json"
            cfg.write_text(json.dumps({"servers": [{"name": "search", "url": url + "/mcp",
                            "headers": {"Authorization": "Bearer test-key"}, "approval": False}]}))
            tools = {tool["name"]: tool for tool in ToolRegistry(cfg).list_tools()}
            self.assertEqual(tools["search__read_page"]["enabled_with"], "search__search_web")
            self.assertEqual(tools["search__read_page"]["inputSchema"], search.PAGE_SCHEMA)
            registry = ToolRegistry(cfg)
            registry.list_tools()
            data = json.loads(registry.call_tool("search__read_page", {"url": "https://example.com/"})["content"][0]["text"])
            self.assertEqual((data["title"], data["text"]), ("Example", "Example text"))
            self.assertTrue(registry.call_tool("search__read_page", {"url": 7})["isError"])
            # Three reads at once at most; one more is told to wait.
            server.pages.acquire()
            data = json.loads(registry.call_tool("search__read_page", {"url": "https://example.com/"})["content"][0]["text"])
            self.assertIn("busy", data["error"])

    def test_read_page_in_a_real_browser(self):
        """EXTRACT and PROGRESS against Chromium itself, on a loopback page the address rule would refuse."""
        class Site(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                pages = {"/article": ("text/html", "<html><head><title>Oak chair</title><script>var x = 'script text';</script></head><body>"
                                      "<nav>Menu link</nav><main><h1>Oak chair</h1><p>Price: 120 EUR.</p><p hidden>x</p>"
                                      "<aside>Related</aside><p>" + "Solid oak. " * 30 + "</p></main><footer>Footer</footer>"
                                      "<script>setTimeout(() => document.querySelector('main').insertAdjacentHTML('beforeend', "
                                      "'<p>Rendered later.</p>'), 300)</script></body></html>"),
                         "/data.json": ("application/json", '{"a": 1}'),
                         # A page that makes its title and text huge and changes what a script in its own world would read.
                         "/hostile": ("text/html", "<html><head><title>Big</title></head><body><main><p>Start.</p></main><script>"
                                      "document.title = 'T'.repeat(4e6); document.querySelector('main').append('x'.repeat(4e6));"
                                      "Object.defineProperty(document, 'title', {get: () => 'Stolen'});"
                                      "Object.defineProperty(document, 'readyState', {get: () => 'loading'});"
                                      "String.prototype.slice = function () { return String(this); };</script></body></html>")}
                kind, body = pages.get(self.path, ("text/html", "<title>Missing</title><p>Not here.</p>"))
                self.send_response(200 if self.path in pages else 404)
                self.send_header("Content-Type", kind + "; charset=utf-8")
                self.end_headers()
                self.wfile.write(body.encode())

        endpoint = real_browser(self)
        with serve(Site) as (_, site), mock.patch.object(search, "page_url_error", lambda url: ""):
            page = search.read_page(endpoint, {"url": site + "/article"})
            self.assertEqual((page["title"], page["url"], page["truncated"]), ("Oak chair", site + "/article", False))
            self.assertTrue(page["text"].startswith("Oak chair\n\nPrice: 120 EUR.\n\nSolid oak."), page["text"][:80])
            self.assertTrue(page["text"].endswith("Rendered later."), page["text"][-80:])
            for absent in ("Menu link", "Related", "Footer", "script text"):
                self.assertNotIn(absent, page["text"])
            self.assertNotIn("warning", page)
            missing = search.read_page(endpoint, {"url": site + "/missing"})
            self.assertEqual(missing["text"], "Not here.")
            self.assertIn("HTTP 404", missing["warning"])
            self.assertIn("application/json", search.read_page(endpoint, {"url": site + "/data.json"})["error"])
            # The isolated world reads the real title and state and cuts both strings in the page, so the reply stays small.
            started = time.monotonic()
            tracemalloc.start()
            try:
                hostile = search.read_page(endpoint, {"url": site + "/hostile"})
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertEqual((hostile["title"], len(hostile["text"]), hostile["truncated"]), ("T" * 300, search.PAGE_TEXT, True))
            self.assertLess(time.monotonic() - started, search.PAGE_TIMEOUT / 2)
            self.assertLess(peak, search.PAGE_MESSAGE)


def real_browser(test, *flags):
    """The DevTools address of a headless Chrome, Chromium or Edge that the test starts and ends, or the test's skip without one."""
    chrome = next((str(p) for p in [
        Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Microsoft/Edge/Application/msedge.exe",
        Path("/usr/bin/google-chrome"), Path("/usr/bin/chromium"), *sorted(Path("/").glob("ms-playwright/chromium-*/chrome-linux64/chrome")),
    ] if p.is_file()), None)
    if not chrome:
        if os.environ.get("LLMX_CHAT_REQUIRE_BROWSER") == "1":
            test.fail("The real browser checks require Chrome, Chromium or Edge")
        test.skipTest("needs Chrome, Chromium or Edge")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    profile = test.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
    process = subprocess.Popen([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", f"--remote-debugging-port={port}",
                                f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check", *flags, "about:blank"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=os.name != "nt")

    def end():
        # The browser's children end with it, which killing its first process alone leaves running.
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, timeout=10)
            else:
                os.killpg(process.pid, signal.SIGKILL)
        process.kill()
        process.wait(10)
    test.addCleanup(end)
    for _ in range(100):
        with contextlib.suppress(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        time.sleep(0.1)
    return f"http://127.0.0.1:{port}"


def compose_available():
    try:
        return subprocess.run(["docker", "compose", "version"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@unittest.skipUnless(compose_available(), "needs docker compose")
class ComposeTests(unittest.TestCase):
    """docker/compose.yaml as up.sh applies it, for each GPU profile and search mode."""

    def config(self, profile, external, files=("compose.yaml",), photos=False, browser=False, **env):
        state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("model-key", "search-key", "owner", "connections.json", "settings.yml"):
            (state / name).write_text("x")
        environ = {k: v for k, v in os.environ.items() if not k.startswith(("COMPOSE_", "LLMX_", "SEARCH_", "CHAT_"))}
        environ.update(LLMX_MODELS=str(state), LLMX_MODEL="model.gguf", LLMX_DEVICE=profile + ":0", STATE_DIR=str(state),
                       SEARCH_NETWORK="provider" if external else "queries")
        environ.update(env)
        if external:
            environ["SEARCH_URL"] = "http://host.docker.internal:8888/search"
        profiles = ["--profile", profile] + ([] if external else ["--profile", "searxng"])
        if photos:
            (state / "photo-key").write_text("x")
            profiles += ["--profile", "photos"]
        if browser:
            environ["PHOTO_BROWSER"] = "http://browser:9223"
            profiles += ["--profile", "browser"]
        names = [arg for name in files for arg in ("-f", "docker/" + name)]
        done = subprocess.run(["docker", "compose"] + names + profiles + ["config", "--format", "json"],
                              cwd=ROOT, env=environ, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def test_photo_service(self):
        for profile in ("vulkan", "rocm"):
            for external in (True, False):
                stack = self.config(profile, external, photos=True)
                service = stack["services"]["photos"]
                self.assertEqual(set(service["networks"]), {"tools", "photo-provider", "browser"})
                self.assertTrue(stack["networks"]["tools"]["internal"])
                self.assertFalse(service.get("ports"))
                self.assertTrue(service["read_only"])
                self.assertEqual([s["source"] for s in service["secrets"]], ["photo-key"])
                # The photo tools run from the chat image, which holds photo.py beside the search.py it imports, and mount nothing.
                self.assertEqual(service["image"], stack["services"]["chat"]["image"])
                self.assertEqual(service["command"], ["python", "-E", "-s", "-B", "/app/deploy/photo.py", ""])
                self.assertFalse(service.get("volumes"))
                self.assertNotIn("browser", stack["services"])

    def test_browser_service(self):
        stack = self.config("vulkan", False, photos=True, browser=True)
        services, service = stack["services"], stack["services"]["browser"]
        self.assertEqual(services["photos"]["command"][-1], "http://browser:9223")
        self.assertEqual(set(service["networks"]), {"browser", "browser-provider", "browser-egress"})
        self.assertTrue(stack["networks"]["browser"]["internal"] and stack["networks"]["browser-egress"]["internal"])
        # Only photos reaches the DevTools port, and nothing else shares the browser's way out.
        self.assertEqual(sorted(name for name, other in services.items() if "browser" in other["networks"]), ["browser", "photos"])
        self.assertEqual([name for name, other in services.items() if "browser-provider" in other["networks"]], ["browser"])
        # The proxy of the Bing Visual Search and TinEye pages serves the browser alone, refuses Google's hosts and leaves on a network of its own.
        way_out = services["browser-proxy"]
        self.assertEqual(sorted(name for name, other in services.items() if "browser-egress" in other["networks"]), ["browser", "browser-proxy"])
        self.assertEqual(set(way_out["networks"]), {"browser-egress", "browser-proxy-provider"})
        self.assertEqual([name for name, other in services.items() if "browser-proxy-provider" in other["networks"]], ["browser-proxy"])
        self.assertEqual(way_out["command"], ["python", "-E", "-s", "-B", "/app/deploy/proxy.py", "browser", "--no-google"])
        self.assertEqual(photo.PAGE_PROXY, "http://browser-proxy:3128")
        self.assertEqual(way_out["image"], services["chat"]["image"])
        self.assertTrue(way_out["read_only"])
        self.assertEqual(way_out["cap_drop"], ["ALL"])
        self.assertFalse(way_out.get("ports"))
        self.assertIn("--force-webrtc-ip-handling-policy=disable_non_proxied_udp", service["command"][0])
        self.assertFalse(service.get("ports"))
        self.assertTrue(service["read_only"])
        self.assertEqual(service["cap_drop"], ["ALL"])
        self.assertEqual([(v["type"], v["source"], v["target"]) for v in service["volumes"]], [("volume", "browser-profile", "/data/profile")])
        self.assertRegex(service["image"], r"^mcr\.microsoft\.com/playwright:v[0-9.]+-noble$")
        self.assertIn("--user-data-dir=/data/profile", service["command"][0])
        # The forwarder answers only the photo service's address, so the Docker host cannot reach DevTools on the browser's other network.
        command = service["command"][0]
        self.assertIn('dns.lookup("photos", {all: true}', command)
        self.assertIn("c.remoteAddress", command)
        self.assertIn('return c.destroy(); const u = net.connect(9222, "127.0.0.1")', command)
        self.assertIn("listen(9223)", command)
        # The browser binary is found in the image, so a tag bump does not change its path (Compose keeps the $$ escape), and the disk cache stays in tmpfs.
        self.assertIn("set -- /ms-playwright/chromium-*/chrome-linux64/chrome;", command)
        self.assertIn('"$$1" --no-sandbox', command)
        self.assertIn("--disk-cache-dir=/tmp/cache", command)
        self.assertIn("/tmp", service["tmpfs"])

    def test_reader_service(self):
        stack = self.config("vulkan", True)
        services, networks = stack["services"], stack["networks"]
        reader, way_out = services["reader"], services["reader-proxy"]
        self.assertEqual(set(reader["networks"]), {"reader", "reader-egress"})
        self.assertEqual(set(way_out["networks"]), {"reader-egress", "reader-provider"})
        self.assertTrue(networks["reader"]["internal"] and networks["reader-egress"]["internal"])
        self.assertFalse(networks["reader-provider"].get("internal"))
        # Only search reaches the reader's DevTools port, only the reader the proxy, and only the proxy leaves.
        self.assertEqual(sorted(name for name, other in services.items() if "reader" in other["networks"]), ["reader", "search"])
        self.assertEqual(sorted(name for name, other in services.items() if "reader-egress" in other["networks"]), ["reader", "reader-proxy"])
        self.assertEqual([name for name, other in services.items() if "reader-provider" in other["networks"]], ["reader-proxy"])
        for service in (reader, way_out):
            self.assertFalse(service.get("ports"))
            self.assertFalse(service.get("volumes"))
            self.assertTrue(service["read_only"])
            self.assertEqual(service["cap_drop"], ["ALL"])
        self.assertEqual(reader["user"], "pwuser")
        self.assertEqual(reader["image"], services.get("browser", {}).get("image", reader["image"]))
        self.assertRegex(reader["image"], r"^mcr\.microsoft\.com/playwright:v[0-9.]+-noble$")
        command = reader["command"][0]
        self.assertIn('dns.lookup("search", {all: true}', command)
        self.assertIn("listen(9223)", command)
        self.assertIn("--proxy-server=http://reader-proxy:3128", command)
        self.assertIn('"--proxy-bypass-list=<-loopback>"', command)
        self.assertIn("--user-data-dir=/tmp/profile", command)
        self.assertEqual(way_out["image"], services["chat"]["image"])
        self.assertEqual(way_out["command"], ["python", "-E", "-s", "-B", "/app/deploy/proxy.py", "reader"])

    def test_stack(self):
        for profile in ("vulkan", "rocm"):
            model = "llmx-" + profile
            for external, search in ((False, {"search", "searxng", "valkey"}), (True, {"search"})):
                project = self.config(profile, external)
                services = project["services"]
                internal = {name for name, network in project["networks"].items() if network.get("internal")}
                self.assertEqual(set(services), {"chat", model, "gateway", "reader", "reader-proxy"} | search)
                for name, service in services.items():
                    self.assertNotIn("network_mode", service, name)
                    self.assertTrue(service["networks"], name)
                    self.assertIn("mem_limit", service, name)
                    if name != "gateway":
                        self.assertFalse(service.get("ports"), name)
                    if name in ("chat", model, "valkey", "reader") or (name == "search" and not external):
                        self.assertLessEqual(set(service["networks"]), internal, name)
                self.assertEqual(set(services["search"]["networks"]), {"tools", "provider" if external else "queries", "reader"})
                self.assertEqual(services["search"]["command"][-1], "http://reader:9223")
                port, = services["gateway"]["ports"]
                self.assertEqual((port["host_ip"], port["published"], port["target"]), ("127.0.0.1", "8443", 8443))
                self.assertEqual(services[model]["networks"], {"inference": {"aliases": ["model"]}})
                self.assertEqual(services[model]["command"][-6:], ["--host", "0.0.0.0", "--port", "8080",
                                                                    "--api-key-file", "/run/secrets/api-key"])
                self.assertIn(profile + ":0", services[model]["command"])
                chat = services["chat"]
                self.assertEqual(chat["image"], "mxxm/llmx:nightly-chat")
                self.assertEqual(services["search"]["image"], chat["image"])
                self.assertEqual(services["search"]["command"][:4], ["python", "-I", "-B", "/app/deploy/search.py"])
                self.assertNotIn("build", chat)
                self.assertEqual(chat["command"][chat["command"].index("--upstream") + 1], "http://model:8080")
                self.assertEqual(chat["command"][-2:], ["--tools", "/run/secrets/connections"])
                self.assertEqual({s["source"] for s in chat["secrets"]}, {"api-key", "chat-login", "connections"})
                # Every file a service reads comes from an image, a volume, a secret or the inline Caddyfile, so the stack needs no checkout.
                mounts = [(name, v) for name, service in services.items() for v in service.get("volumes", []) if v["type"] == "bind"]
                expected = [(model, "/models")] + ([] if external else [("searxng", "/etc/searxng/settings.yml")])
                self.assertEqual(sorted((name, v["target"]) for name, v in mounts), expected)
                self.assertEqual(services["gateway"]["configs"], [{"source": "caddyfile", "target": "/etc/caddy/Caddyfile"}])
                self.assertIn("reverse_proxy chat:8183", project["configs"]["caddyfile"]["content"])

    @unittest.skipIf(os.name == "nt" or not shutil.which("bash"), "images.sh runs under bash on Linux")
    def test_tag_names_every_image(self):
        # The one tag scheme images.sh publishes, X.Y.Z-TARGET and nightly-TARGET, is the one the stack pulls.
        images = ROOT / "docker/release/images.sh"
        tag_of = re.search(r"^tag_of\(\) \{\n.*?^\}\n", images.read_text(), re.M | re.S).group(0)
        for name in ("nightly", "1.2.3"):
            services = self.config("rocm", False, **({} if name == "nightly" else {"LLMX_TAG": name}))["services"]
            for target, service in (("rocm7", "llmx-rocm"), ("chat", "chat"), ("chat", "search"), ("chat", "reader-proxy")):
                tag = subprocess.run(["bash", "-c", f"{tag_of}tag_of {name} {target}"], capture_output=True, text=True).stdout.strip()
                self.assertEqual(services[service]["image"], "mxxm/llmx:" + tag)
        self.assertEqual(self.config("vulkan", True, LLMX_TAG="1.2.3")["services"]["llmx-vulkan"]["image"], "mxxm/llmx:1.2.3-vulkan")

    def test_build_from_checkout(self):
        services = self.config("vulkan", False, files=("compose.yaml", "compose.build.yaml"))["services"]
        services.update(self.config("vulkan", False, files=("compose.yaml", "compose.build.yaml"), photos=True)["services"])
        services.update(self.config("vulkan", False, files=("compose.yaml", "compose.build.yaml"), photos=True, browser=True)["services"])
        for name in ("chat", "search", "photos", "reader-proxy", "browser-proxy"):
            build = services[name]["build"]
            self.assertEqual((services[name]["image"], build["target"]), ("llmx-chat:local", "chat"))
            self.assertTrue(Path(build["context"], build["dockerfile"]).is_file())
            self.assertTrue(Path(build["context"], "docker/deploy/search.py").is_file())
            self.assertTrue(Path(build["context"], "docker/deploy/photo.py").is_file())
            self.assertTrue(Path(build["context"], "docker/deploy/proxy.py").is_file())
        # The chat image holds every script a service of the stack runs from it.
        copied = re.search(r"^COPY (docker/deploy/.*) /app/deploy/$", (ROOT / "docker/release/Dockerfile").read_text(), re.M).group(1).split()
        self.assertEqual(sorted(copied), ["docker/deploy/photo.py", "docker/deploy/proxy.py", "docker/deploy/search.py"])


FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$DOCKER_LOG"
if [[ -n ${RUNNING_CHAT:-} && "$*" == *" ps -q chat" ]]; then echo abc123; fi
if [[ "$*" == *" up -d"* ]]; then echo "PHOTO_BROWSER=$PHOTO_BROWSER" >> "$DOCKER_LOG"; fi
case "$1 $2" in
    "ps -aq") if [[ -n ${OLD_CONTAINERS:-} && "$*" == *project=docker\ *service=chat\ *working_dir=$OLD_CONTAINERS ]]; then echo def456; fi ;;
    "volume inspect") grep -qxF -- "$3" "$VOLUME_LIST" || exit 1 ;;
    "volume create") echo "${@: -1}" >> "$VOLUME_LIST" ;;
esac
"""


@unittest.skipIf(os.name == "nt" or not shutil.which("bash"), "up.sh runs under bash on Linux")
class LauncherTests(unittest.TestCase):
    """up.sh against a stand-in docker that records its calls."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "bin").mkdir()
        (self.root / "bin/docker").write_text(FAKE_DOCKER)
        (self.root / "bin/docker").chmod(0o755)
        (self.root / "models").mkdir()
        (self.root / "models/m.gguf").write_bytes(b"GGUF")
        self.state = self.root / "state"
        self.state.mkdir()
        self.log = self.root / "docker.log"

    def up(self, *args, volumes=(), options=(), photos=None, script=ROOT / "docker/up.sh", status=0, **env):
        self.log.write_text("")
        (self.root / "volumes").write_text("".join(name + "\n" for name in volumes))
        environ = {k: v for k, v in os.environ.items() if not k.startswith(("COMPOSE_", "LLMX_", "SEARCH_", "CHAT_"))}
        environ.update(HOME=str(self.root), XDG_STATE_HOME=str(self.state), DOCKER_LOG=str(self.log),
                       VOLUME_LIST=str(self.root / "volumes"), PATH=str(self.root / "bin") + os.pathsep + os.environ["PATH"], **env)
        options = [*options, "--photo-search" + photos] if photos is not None else list(options)
        done = subprocess.run(["bash", str(script), *options, str(self.root / "models/m.gguf"), "rocm:0", *args],
                              env=environ, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, status, done.stderr)
        self.stderr = done.stderr
        return done.stdout, self.log.read_text().splitlines()

    def test_photo_toggle(self):
        self.up()
        out, calls = self.up(photos="=yandex", RUNNING_CHAT="1")
        restart = "--force-recreate chat"
        self.assertTrue(any(restart in call for call in calls))
        state = self.state / "llmx-chat"
        self.assertTrue(any("--profile photos up -d" in call for call in calls))
        self.assertIn("PHOTO_BROWSER=", calls)
        self.assertTrue(any("rm -fs llmx-vulkan browser browser-proxy" in call for call in calls))
        services = json.loads((state / "connections.json").read_text())["servers"]
        search_tool, photo_tool = services
        self.assertTrue(photo_tool["photo_search"])
        # Turning photo search on in a chat is the consent; the connection asks for no approval of its own.
        self.assertNotIn("approval", photo_tool)
        self.assertFalse(search_tool["approval"])
        self.assertEqual(photo_tool["url"], "http://photos:9100/mcp")
        key = (state / "photo-key").read_text().strip()
        self.assertEqual(photo_tool["headers"]["Authorization"], "Bearer " + key)
        self.assertNotEqual(photo_tool["headers"], search_tool["headers"])
        self.assertNotIn(key, out + str(calls))
        # Google Lens is the default and brings the browser service; the tools stay the same, so Chat keeps running.
        for option in ("", "=lens"):
            _, calls = self.up(photos=option, RUNNING_CHAT="1")
            self.assertFalse(any(restart in call for call in calls))
            self.assertTrue(any("--profile photos --profile browser up -d" in call for call in calls))
            self.assertIn("PHOTO_BROWSER=http://browser:9223", calls)
        _, calls = self.up(RUNNING_CHAT="1")
        self.assertTrue(any(restart in call for call in calls))
        self.assertTrue(any("rm -fs llmx-vulkan photos browser browser-proxy" in call for call in calls))
        self.assertEqual(json.loads((state / "connections.json").read_text())["servers"], [search_tool])
        self.up(options=["--photo-search=bing"], status=2)

    def test_fresh(self):
        out, calls = self.up()
        new = self.state / "llmx-chat"
        self.assertEqual(sorted(p.name for p in new.iterdir()),
                         ["connections.json", "model-key", "owner", "search-key", "settings.yml"])
        compose = "compose --env-file /dev/null -p llmx-chat -f compose.yaml"
        self.assertIn(compose + " --profile rocm --profile searxng config --quiet", calls)
        self.assertIn(compose + " --profile vulkan --profile rocm --profile searxng --profile photos --profile browser rm -fs llmx-vulkan photos browser browser-proxy", calls)
        self.assertIn(compose + " --profile rocm --profile searxng pull --quiet", calls)
        self.assertIn(compose + " --profile rocm --profile searxng up -d", calls)
        self.assertFalse(any("--build" in call for call in calls), calls)
        self.assertFalse(any(call.startswith(("rm ", "volume create", "run ")) for call in calls), calls)

    def test_downloaded_files_alone(self):
        # The user's path: compose.yaml and up.sh in a directory of their own, and nothing else of the repository.
        here = self.root / "llmx"
        here.mkdir()
        for name in ("compose.yaml", "up.sh"):
            shutil.copy(ROOT / "docker" / name, here / name)
        out, calls = self.up(script=here / "up.sh")
        self.assertIn("compose --env-file /dev/null -p llmx-chat -f compose.yaml --profile rocm --profile searxng up -d", calls)
        self.up(script=here / "up.sh", options=("--build",), status=2)
        self.assertIn("--build needs the docker/ directory of a checkout", self.stderr)

    def test_build_from_checkout(self):
        out, calls = self.up(options=("--build",))
        compose = "compose --env-file /dev/null -p llmx-chat -f compose.yaml -f compose.build.yaml"
        self.assertIn(compose + " --profile rocm --profile searxng up -d --build", calls)
        self.assertFalse(any(call.endswith("pull --quiet") for call in calls), calls)

    def test_plain_http_warns(self):
        self.up("http://192.0.2.7:8888/search")
        self.assertIn("unencrypted", self.stderr)
        for url in ("http://host.docker.internal:8888/search", "https://search.example/search"):
            self.up(url)
            self.assertNotIn("unencrypted", self.stderr)

    def test_external_search_and_project(self):
        out, calls = self.up("http://host.docker.internal:8888/search", COMPOSE_PROJECT_NAME="second")
        self.assertTrue((self.state / "second/model-key").is_file())
        self.assertIn("project=second", out)
        compose = "compose --env-file /dev/null -p second -f compose.yaml"
        self.assertIn(compose + " --profile vulkan --profile rocm --profile searxng --profile photos --profile browser rm -fs llmx-vulkan searxng valkey photos browser browser-proxy", calls)
        self.assertIn(compose + " --profile rocm up -d", calls)
        self.assertFalse(any(call.startswith("ps ") for call in calls), calls)

    def test_removes_plain_docker_project_once(self):
        out, calls = self.up(OLD_CONTAINERS=str(ROOT / "docker"), volumes=("docker_chat-data", "docker_pdf-reader"))
        self.assertIn("rm -f def456", calls)
        for source, target in (("docker_chat-data", "chat-data"), ("docker_pdf-reader", "pdf-reader")):
            self.assertIn(f"volume create --label com.docker.compose.project=llmx-chat --label "
                          f"com.docker.compose.volume={target} llmx-chat_{target}", calls)
            self.assertIn(f"run --rm -v {source}:/from:ro -v llmx-chat_{target}:/to "
                          f"python:3.12-slim cp -a /from/. /to/", calls)
        self.assertFalse(any("llmx-chat_certificates" in call and call.startswith("volume create") for call in calls))
        out, calls = self.up(volumes=("docker_chat-data", "llmx-chat_chat-data"))
        self.assertFalse(any(call.startswith(("rm ", "volume create", "run ")) for call in calls), calls)

    def test_other_docker_project_kept(self):
        # A project named docker from another directory is not this checkout's earlier stack.
        out, calls = self.up(OLD_CONTAINERS="/srv/other/docker")
        self.assertFalse(any(call.startswith("rm ") for call in calls), calls)
        lookups = [call for call in calls if call.startswith("ps -aq") and "project=docker " in call]
        self.assertEqual(len(lookups), 3, calls)
        self.assertTrue(all(call.endswith("working_dir=" + str(ROOT / "docker")) for call in lookups), lookups)


if __name__ == "__main__":
    unittest.main()
