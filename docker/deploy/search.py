"""Stateless HTTP MCP bridge for an operator-selected SearXNG instance."""

import hmac
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import urlencode, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request


TOOLS = {
    "search_web": ("general", "Find web pages. Cite the original URLs. Snippets are not full articles."),
    "search_images": ("images", "Find existing pictures. Include sources. Do not claim to have seen them."),
    "search_videos": ("videos", "Find videos. Link the original titles and sources. Do not claim to have watched them."),
}
# Under Chat's 30-second tool request timeout, above SearXNG's 20-second engine limit.
TIMEOUT = 25
SCHEMA = {"type": "object", "required": ["query"], "additionalProperties": False, "properties": {
    "query": {"type": "string", "minLength": 1, "maxLength": 1000},
    "max_results": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10}}}


def link(value):
    if not isinstance(value, str) or len(value) > 4096:
        return ""
    try:
        url = urlsplit(value)
        if url.scheme in ("https", "http") and url.hostname and url.username is None:
            return value
    except ValueError:
        pass
    return ""


def results(tool, query, items, limit):
    category, instruction = TOOLS[tool]
    rows, seen = [], set()
    for item in items:
        if not isinstance(item, dict):
            continue
        def text(key, size=256):
            value = item.get(key)
            return value[:size] if isinstance(value, str) else ""

        source = link(item.get("url"))
        thumb = link(item.get("thumbnail_src"))
        url = (link(item.get("img_src")) or thumb) if category == "images" else source
        if not url or url in seen:
            continue
        seen.add(url)
        row = dict(title=text("title"), engine=text("engine", 80))
        if category == "images":
            row.update(image_url=url, thumbnail_url=thumb, source_url=source)
        elif category == "videos":
            row.update(url=url, thumbnail=link(item.get("thumbnail")) or thumb,
                       description=text("content", 800), duration=text("length", 64))
        else:
            row.update(url=url, snippet=text("content", 800))
        rows.append(row)
        if len(rows) == limit:
            break
    field = "results" if category == "general" else category
    result = {"query": query, field: rows, "instruction": instruction}
    # Chat limits the inline JSON it renders. Keep whole results only.
    while rows and len(json.dumps(result)) > 60000:
        rows.pop()
    result["count"] = len(rows)
    return result


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def search(endpoint, tool, args):
    query = args.get("query")
    count = args.get("max_results", 10)
    if (not isinstance(query, str) or not query.strip() or len(query) > 1000 or
            type(count) is not int or set(args) - {"query", "max_results"}):
        raise ValueError("Invalid search arguments")
    query = query.strip()
    params = urlencode(dict(q=query, categories=TOOLS[tool][0], format="json"))
    request = Request(endpoint + "?" + params, headers={"Accept": "application/json"})
    with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=TIMEOUT) as response:
        raw = response.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("Search response too large")
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Invalid results")
    result = results(tool, query, data["results"], max(1, min(20, count)))
    if data.get("unresponsive_engines"):
        result["warning"] = "Some search engines did not respond. Results may be incomplete."
    return result


class Handler(BaseHTTPRequestHandler):
    limit = 16384
    schema = SCHEMA
    catalog = TOOLS

    def describe(self, name, description):
        return dict(name=name, description=description, inputSchema=self.schema,
                    annotations={"readOnlyHint": True, "openWorldHint": True})

    def query(self, tool, args):
        return search(self.server.endpoint, tool, args)

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def send(self, code, payload=None):
        data = b"" if payload is None else json.dumps(payload, ensure_ascii=True).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/mcp":
            return self.send(404)
        if self.headers.get("Origin") or not hmac.compare_digest(
                self.headers.get("Authorization", "").encode(), self.server.authorization):
            return self.send(403)
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            return self.send(415)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= self.limit:
                return self.send(413)
        except ValueError:
            return self.send(400)
        self.handle_message(n)

    def handle_message(self, n):
        try:
            rpc = json.loads(self.rfile.read(n))
        except (ValueError, RecursionError):
            return self.send(400)
        if not isinstance(rpc, dict) or rpc.get("jsonrpc") != "2.0":
            return self.send(400)
        method = rpc.get("method")
        if method == "notifications/initialized":
            return self.send(202)
        msg = {"jsonrpc": "2.0", "id": rpc.get("id")}
        if method == "initialize":
            msg["result"] = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                             "serverInfo": {"name": "llmx-search", "version": "1"}}
        elif method == "tools/list":
            msg["result"] = {"tools": [self.describe(name, desc) for name, (_, desc) in self.catalog.items()]}
        elif method == "tools/call":
            params = rpc.get("params")
            if (not isinstance(params, dict) or not isinstance(params.get("name"), str)
                    or params["name"] not in self.catalog or not isinstance(params.get("arguments"), dict)):
                msg["error"] = {"code": -32602, "message": "Invalid tool or arguments"}
            else:
                try:
                    data = self.query(params["name"], params["arguments"])
                    msg["result"] = {"content": [{"type": "text", "text": json.dumps(data)}]}
                except (ValueError, OSError, HTTPException, RecursionError):
                    msg["result"] = {"isError": True, "content": [{"type": "text",
                                      "text": "Search failed. Check the query and the search service."}]}
        else:
            msg["error"] = {"code": -32601, "message": "Unknown method"}
        self.send(200, msg)


if __name__ == "__main__":
    key = Path("/run/secrets/search-key").read_bytes().strip()
    if not link(sys.argv[1]) or len(key) < 32:
        sys.exit("Search needs a provider and a private key")
    with ThreadingHTTPServer(("0.0.0.0", 9100), Handler) as server:
        server.authorization = b"Bearer " + key
        server.endpoint = sys.argv[1]
        server.serve_forever()
