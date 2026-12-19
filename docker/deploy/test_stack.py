"""Exercise the actual companion client against a loopback search fixture."""

import base64
import contextlib
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zlib
from unittest import mock
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import photo
import search

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/chat_ui"))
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
        yandex = photo.PROVIDERS[0]

        def reply(content, mime):
            response = mock.Mock(status=200)
            response.headers.get_content_type.return_value = mime
            response.read.return_value = content
            return contextlib.nullcontext(response)

        def request(first, second=None):
            with mock.patch.object(photo, "HTTPSConnection") as connection:
                client = connection.return_value
                client.getresponse.side_effect = [first] + ([second] if second else [])
                result = photo.request_matches(yandex, "image/png", b"fixture", time.monotonic() + 2)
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
        with mock.patch.object(photo, "request_matches", return_value=("Candidates found.", [{"title": "Fixture"}])) as send:
            result = photo.check()
        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["provider"], "Yandex Images")
        send.assert_called_once()
        self.assertEqual(send.call_args.args[:3], (photo.PROVIDERS[0], "image/png", image))

    def test_each_tool_sends_to_its_provider_alone(self):
        image = photo.synthetic_png()
        args = {"image": "data:image/png;base64," + base64.b64encode(image).decode()}
        yandex, lens = photo.PROVIDERS
        empty = "No visual matches returned.", []
        declined = "Provider declined the request.", []
        success = "Candidates found.", [{"title": "Fixture", "url": "https://example.test/fixture"}]
        scenarios = (
            ("search_image_yandex", {}, success, [yandex]),
            ("search_image_yandex", {}, empty, [yandex]),
            ("search_image_yandex", {}, declined, [yandex]),
            ("search_image_yandex", {"Yandex Images": 100}, None, []),
            ("search_image_yandex", {"Google Lens": 100}, success, [yandex]),
            ("search_image_lens", {}, success, [lens]),
        )
        handler = object.__new__(photo.PhotoSearch)
        for tool, cooldown, reply, dispatched in scenarios:
            with self.subTest(tool=tool, cooldown=cooldown, reply=reply), \
                    mock.patch.object(photo, "time") as clock, mock.patch.object(photo, "upload") as send:
                handler.server = mock.Mock(ready=0, cooldown=dict(cooldown))
                clock.monotonic.return_value = 10
                send.return_value = reply
                result = handler.query(tool, args)
                self.assertEqual([call.args[0] for call in send.call_args_list], dispatched)
                for call in send.call_args_list:
                    self.assertEqual(call.args[1:], ("image/png", image, 21))
                name = photo.ROUTES[tool][0]
                if reply is success:
                    self.assertEqual((result["provider"], result["results"]), (name, success[1]))
                else:
                    self.assertEqual(result["results"], [])
                    self.assertEqual(result["warning"], name + " - " + (reply or ("Provider temporarily unavailable.", 0))[0])
                self.assertEqual(handler.server.cooldown.get(name), 7210 if reply is declined else cooldown.get(name))

    def test_discovery_during_photo_search(self):
        with serve(photo.PhotoSearch) as (server, url):
            server.authorization = b"Bearer test"
            server.busy = threading.Lock()
            with server.busy:
                for method in ("initialize", "tools/list"):
                    body = json.dumps(dict(jsonrpc="2.0", id=1, method=method)).encode()
                    req = Request(url + "/mcp", body, {"Authorization": "Bearer test", "Content-Type": "application/json"})
                    with urlopen(req, timeout=3) as response:
                        self.assertIn("result", json.load(response))
                params = dict(name=photo.METHODS[0], arguments={"image": "busy"})
                data = json.dumps(dict(jsonrpc="2.0", id=2, method="tools/call", params=params)).encode()
                headers = {"Authorization": "Bearer test", "Content-Type": "application/json"}
                with urlopen(Request(url + "/mcp", data, headers), timeout=3) as response:
                    self.assertTrue(json.load(response)["result"]["isError"])
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(url + "/mcp", data + b" " * search.Handler.limit, headers), timeout=3)
                self.assertEqual(error.exception.code, 503)

    def test_upload_to_explicit_provider_only(self):
        calls = []

        class Reply:
            headers = mock.Mock()
            headers.get_content_type.return_value = "text/html"

            def __init__(self, host, timeout):
                self.host = host
                self.status = {"yandex.com": 429, "lens.google.com": 303, "www.google.com": 200}[host]

            def request(self, method, path, body, headers):
                calls.append((self.host, method, body, headers))

            def getresponse(self):
                return contextlib.nullcontext(self)

            def getheader(self, name):
                return "https://www.google.com/search?vsrid=test"

            def read(self, size):
                return (b'<a href="javascript:bad()"><img></a><a href="https://google.com/login"><img></a>'
                        b'<a href="https://site.test/a"><img alt="Chair"></a>'
                        b'<a href="https://site.test/a"><img></a><a href="https://site.test/nav">Next</a>')

            def close(self):
                pass

        with serve(photo.PhotoSearch) as (server, url), tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(photo, "upload", photo.request_matches), \
                mock.patch.object(photo, "HTTPSConnection", Reply):
            server.authorization = b"Bearer photo-secret"
            server.busy = threading.RLock()
            server.ready = 0
            server.cooldown = {}
            cfg = Path(tmp) / "config.json"
            cfg.write_text(json.dumps({"servers": [{"name": "photos", "photo_search": True, "url": url + "/mcp",
                            "headers": {"Authorization": "Bearer photo-secret"}, "approval": True}]}))
            registry = ToolRegistry(cfg)
            yandex, lens = registry.list_tools()
            self.assertTrue(yandex["approval"] and lens["approval"])
            self.assertEqual(yandex["photo_provider"], "Yandex Images")
            self.assertEqual(lens["photo_provider"], "Google Lens")

            def send(args, entry=lens):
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
            self.assertFalse(calls)
            refused = json.loads(send({"image": image}, yandex)["content"][0]["text"])
            self.assertEqual(refused["results"], [])
            self.assertIn("declined", refused["warning"])
            self.assertEqual([host for host, *_ in calls], ["yandex.com"])
            server.ready = 0
            self.assertIn("temporarily unavailable", str(send({"image": image}, yandex)))
            self.assertEqual(len(calls), 1)
            server.ready = 0
            response = send({"image": image})
            data = json.loads(response["content"][0]["text"])
            self.assertEqual(data["results"], [{"url": "https://site.test/a", "title": "Chair", "domain": "site.test"}])
            self.assertNotIn(image, str(response))
            self.assertEqual([(host, method) for host, method, *_ in calls],
                             [("yandex.com", "POST"), ("lens.google.com", "POST"), ("www.google.com", "GET")])
            self.assertEqual(calls[0][2], raw)
            self.assertIn(b"encoded_image", calls[1][2])
            for i in range(2):
                self.assertFalse(gps in calls[i][2])
                self.assertIn(raw, calls[i][2])
                self.assertNotIn("Authorization", calls[i][3])
            self.assertIsNone(calls[2][2])
            self.assertIn("20 seconds", str(send({"image": image})))
            self.assertEqual(len(calls), 3)
            server.ready = 0
            with mock.patch.object(Reply, "getheader", return_value="https://elsewhere.test/"):
                self.assertIn("different site or consent", str(send({"image": image})))
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[-1][0], "lens.google.com")
            server.ready = 0
            for bad in (private, raw[:-1], header + b"\xff" * 12, header + chunk(b"IEND")):
                self.assertTrue(send({"image": "data:image/png;base64," + base64.b64encode(bad).decode()}).get("isError"))
            self.assertEqual(len(calls), 4)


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


def compose_available():
    try:
        return subprocess.run(["docker", "compose", "version"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@unittest.skipUnless(compose_available(), "needs docker compose")
class ComposeTests(unittest.TestCase):
    """docker/compose.yaml as up.sh applies it, for each GPU profile and search mode."""

    def config(self, profile, external, files=("compose.yaml",), photos=False, **env):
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
                self.assertEqual(set(service["networks"]), {"tools", "photo-provider"})
                self.assertTrue(stack["networks"]["tools"]["internal"])
                self.assertFalse(service.get("ports"))
                self.assertTrue(service["read_only"])
                self.assertEqual([s["source"] for s in service["secrets"]], ["photo-key"])
                # The photo tools run from the chat image, which holds photo.py beside the search.py it imports, and mount nothing.
                self.assertEqual(service["image"], stack["services"]["chat"]["image"])
                self.assertEqual(service["command"], ["python", "-E", "-s", "-B", "/app/deploy/photo.py"])
                self.assertFalse(service.get("volumes"))

    def test_stack(self):
        for profile in ("vulkan", "rocm"):
            model = "llmx-" + profile
            for external, search in ((False, {"search", "searxng", "valkey"}), (True, {"search"})):
                project = self.config(profile, external)
                services = project["services"]
                internal = {name for name, network in project["networks"].items() if network.get("internal")}
                self.assertEqual(set(services), {"chat", model, "gateway"} | search)
                for name, service in services.items():
                    self.assertNotIn("network_mode", service, name)
                    self.assertTrue(service["networks"], name)
                    self.assertIn("mem_limit", service, name)
                    if name != "gateway":
                        self.assertFalse(service.get("ports"), name)
                    if name in ("chat", model, "valkey") or (name == "search" and not external):
                        self.assertLessEqual(set(service["networks"]), internal, name)
                self.assertEqual(set(services["search"]["networks"]), {"tools", "provider" if external else "queries"})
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
            for target, service in (("rocm7", "llmx-rocm"), ("chat", "chat"), ("chat", "search")):
                tag = subprocess.run(["bash", "-c", f"{tag_of}tag_of {name} {target}"], capture_output=True, text=True).stdout.strip()
                self.assertEqual(services[service]["image"], "mxxm/llmx:" + tag)
        self.assertEqual(self.config("vulkan", True, LLMX_TAG="1.2.3")["services"]["llmx-vulkan"]["image"], "mxxm/llmx:1.2.3-vulkan")

    def test_build_from_checkout(self):
        services = self.config("vulkan", False, files=("compose.yaml", "compose.build.yaml"))["services"]
        services.update(self.config("vulkan", False, files=("compose.yaml", "compose.build.yaml"), photos=True)["services"])
        for name in ("chat", "search", "photos"):
            build = services[name]["build"]
            self.assertEqual((services[name]["image"], build["target"]), ("llmx-chat:local", "chat"))
            self.assertTrue(Path(build["context"], build["dockerfile"]).is_file())
            self.assertTrue(Path(build["context"], "docker/deploy/search.py").is_file())
            self.assertTrue(Path(build["context"], "docker/deploy/photo.py").is_file())


FAKE_DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$DOCKER_LOG"
if [[ -n ${RUNNING_CHAT:-} && "$*" == *" ps -q chat" ]]; then echo abc123; fi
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

    def up(self, *args, volumes=(), options=(), photos=False, script=ROOT / "docker/up.sh", status=0, **env):
        self.log.write_text("")
        (self.root / "volumes").write_text("".join(name + "\n" for name in volumes))
        environ = {k: v for k, v in os.environ.items() if not k.startswith(("COMPOSE_", "LLMX_", "SEARCH_", "CHAT_"))}
        environ.update(HOME=str(self.root), XDG_STATE_HOME=str(self.state), DOCKER_LOG=str(self.log),
                       VOLUME_LIST=str(self.root / "volumes"), PATH=str(self.root / "bin") + os.pathsep + os.environ["PATH"], **env)
        options = [*options, "--photo-search"] if photos else list(options)
        done = subprocess.run(["bash", str(script), *options, str(self.root / "models/m.gguf"), "rocm:0", *args],
                              env=environ, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, status, done.stderr)
        self.stderr = done.stderr
        return done.stdout, self.log.read_text().splitlines()

    def test_photo_toggle(self):
        self.up()
        out, calls = self.up(photos=True, RUNNING_CHAT="1")
        restart = "--force-recreate chat"
        self.assertTrue(any(restart in call for call in calls))
        state = self.state / "llmx-chat"
        self.assertTrue(any("--profile photos up -d" in call for call in calls))
        services = json.loads((state / "connections.json").read_text())["servers"]
        search_tool, photo_tool = services
        self.assertTrue(photo_tool["photo_search"])
        self.assertTrue(photo_tool["approval"])
        self.assertFalse(search_tool["approval"])
        self.assertEqual(photo_tool["url"], "http://photos:9100/mcp")
        key = (state / "photo-key").read_text().strip()
        self.assertEqual(photo_tool["headers"]["Authorization"], "Bearer " + key)
        self.assertNotEqual(photo_tool["headers"], search_tool["headers"])
        self.assertNotIn(key, out + str(calls))
        _, calls = self.up(photos=True, RUNNING_CHAT="1")
        self.assertFalse(any(restart in call for call in calls))
        _, calls = self.up(RUNNING_CHAT="1")
        self.assertTrue(any(restart in call for call in calls))
        self.assertTrue(any("rm -fs llmx-vulkan photos" in call for call in calls))
        self.assertEqual(json.loads((state / "connections.json").read_text())["servers"], [search_tool])

    def test_fresh(self):
        out, calls = self.up()
        new = self.state / "llmx-chat"
        self.assertEqual(sorted(p.name for p in new.iterdir()),
                         ["connections.json", "model-key", "owner", "search-key", "settings.yml"])
        compose = "compose --env-file /dev/null -p llmx-chat -f compose.yaml"
        self.assertIn(compose + " --profile rocm --profile searxng config --quiet", calls)
        self.assertIn(compose + " --profile vulkan --profile rocm --profile searxng --profile photos rm -fs llmx-vulkan photos", calls)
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
        self.assertIn(compose + " --profile vulkan --profile rocm --profile searxng --profile photos rm -fs llmx-vulkan searxng valkey photos", calls)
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
