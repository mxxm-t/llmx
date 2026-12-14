"""Exercise the actual companion client against a loopback search fixture."""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import search

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/chat_ui"))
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


if __name__ == "__main__":
    unittest.main()
