"""Verify that every Chat account uses only its own state and permissions."""

from contextlib import closing
import http.client
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from server import Application, Server, load_accounts
from store import Store
from test_server import FakeUpstream
from test_tools import FakeMCP


ACCOUNTS = {
    "operator": {"role": "owner", "password": "owner-test-password"},
    "alice": {"role": "member", "password": "alice-test-password"},
    "bob": {"role": "member", "password": "bob-test-password"},
}


class AccountFileTests(unittest.TestCase):
    def test_account_file_refuses_duplicate_invalid_and_unowned_records(self):
        examples = [
            '{"owner": {}, "owner": {}}',
            json.dumps({"../../x": ACCOUNTS["operator"]}),
            json.dumps({"a": ACCOUNTS["alice"]}),
            json.dumps({"a": ACCOUNTS["operator"], "b": ACCOUNTS["operator"]}),
            json.dumps({"a": dict(ACCOUNTS["operator"], password="short")}),
            json.dumps({"a": dict(ACCOUNTS["operator"], tool_groups=["private"])}),
            json.dumps({"a": ACCOUNTS["operator"], "b": dict(ACCOUNTS["alice"], tool_groups=["x", "x"])}),
        ]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "accounts.json"
            for value in examples:
                path.write_text(value, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Invalid account file"):
                    load_accounts(path)
            path.write_text(json.dumps(ACCOUNTS), encoding="utf-8")
            self.assertEqual(load_accounts(path), ACCOUNTS)

    def test_owner_binding_preserves_legacy_data_and_refuses_a_different_owner(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "chat.sqlite3"
            legacy = Store(path)
            record = legacy.create_chat({"title": "Original owner's conversation"})
            legacy.close()
            app = Application(path, "http://127.0.0.1:8090", accounts=ACCOUNTS)
            try:
                self.assertEqual(app.store.chat(record["id"])["title"], "Original owner's conversation")
                self.assertEqual(app.accounts["alice"].store.chats(), [])
            finally:
                app.close()
            replacement = {"different-owner": ACCOUNTS["operator"]}
            with self.assertRaisesRegex(ValueError, "bound to a different owner"):
                Application(path, "http://127.0.0.1:8090", accounts=replacement)


class AccountRoutesTests(unittest.TestCase):
    def start_server(self, server):
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        return server

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        upstream = self.start_server(ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream))
        mcp = self.start_server(ThreadingHTTPServer(("127.0.0.1", 0), FakeMCP))
        self.addCleanup(setattr, FakeMCP, "mode", FakeMCP.mode)
        FakeMCP.mode = "account_permissions"
        tool_config = self.root / "tools.json"
        url = f"http://127.0.0.1:{mcp.server_address[1]}/mcp"
        tool_config.write_text(json.dumps({"servers": [{"name": "search", "url": url},
                                                       {"name": "operator", "url": url}]}), encoding="utf-8")
        accounts = dict(ACCOUNTS, bob=dict(ACCOUNTS["bob"], tool_groups=["search"]))
        existing = self.root / "chat.sqlite3"
        self.app = Application(existing, f"http://127.0.0.1:{upstream.server_address[1]}", tool_config, accounts=accounts)
        self.httpd = self.start_server(Server(("127.0.0.1", 0), self.app))
        self.owner = self.login("operator")
        self.alice = self.login("alice")
        self.bob = self.login("bob")

    def connection(self):
        return http.client.HTTPConnection(*self.httpd.server_address, timeout=4)

    def request(self, method, path, cookie=None, body=None, status=200):
        headers = {"Cookie": cookie} if cookie else {}
        if body is not None:
            headers.update({"Content-Type": "application/json", "X-Chat-Request": "1"})
            body = json.dumps(body)
        with closing(self.connection()) as client:
            client.request(method, path, body=body, headers=headers)
            reply = client.getresponse()
            data = reply.read()
            self.assertEqual(reply.status, status, (path, data[:256]))
            if reply.headers.get_content_type() == "application/json":
                data = json.loads(data)
            return data, reply.headers

    def login(self, name, previous=None):
        _, headers = self.request("POST", "/api/login", previous,
                                  dict(username=name, password=ACCOUNTS[name]["password"]))
        return headers["Set-Cookie"].split(";", 1)[0]

    def test_member_logins_evict_only_that_members_oldest_session(self):
        original, digests = self.app.digest, {}
        self.app.digest = lambda password, username="": digests.setdefault((password, username), original(password, username))
        for _ in range(64):
            self.app.login(ACCOUNTS["alice"]["password"], "127.0.0.1", "alice")
        self.assertIs(self.app.account_for(self.owner), self.app)
        self.assertIs(self.app.account_for(self.bob), self.app.accounts["bob"])
        self.assertIsNone(self.app.account_for(self.alice))

    def test_logins_in_the_hash_count_toward_the_limit_and_leave_no_failure(self):
        original, parked, release, lock = self.app.digest, [], threading.Event(), threading.Lock()

        def slow(password, username=""):
            with lock:
                parked.append(username)
            release.wait(10)
            return original(password, username)

        self.app.digest = slow
        workers = [threading.Thread(target=self.app.login, args=(ACCOUNTS["alice"]["password"], "127.0.0.1", "alice")) for _ in range(10)]
        for worker in workers:
            worker.start()
        try:
            deadline = time.monotonic() + 10
            while len(parked) < 10 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(parked), 10, "ten logins of one address were not hashed at once")
            with self.assertRaisesRegex(ValueError, "Too many attempts"):
                self.app.login(ACCOUNTS["alice"]["password"], "127.0.0.1", "alice")
        finally:
            release.set()
            for worker in workers:
                worker.join(10)
        self.assertEqual(self.app.failures, {}, "a login that succeeded left a failure record")

    def test_password_digest_runs_outside_the_auth_lock(self):
        original, started, release = self.app.digest, threading.Event(), threading.Event()

        def slow(password, username=""):
            started.set()
            release.wait(10)
            return original(password, username)

        self.app.digest = slow
        worker = threading.Thread(target=self.app.login, args=(ACCOUNTS["alice"]["password"], "127.0.0.1", "alice"))
        worker.start()
        try:
            self.assertTrue(started.wait(10))
            self.assertTrue(self.app.auth_lock.acquire(timeout=1), "a login held the auth lock while it hashed the password")
            self.app.auth_lock.release()
            self.assertIs(self.app.account_for(self.owner), self.app)
        finally:
            release.set()
            worker.join(10)

    def test_workspace_history_search_attachments_runs_and_previews_are_private(self):
        saved = self.request("POST", "/account/alice/api/chats", self.alice,
                             {"title": "Alice private notebook"}, 201)[0]
        temp = self.request("POST", "/account/alice/api/chats", self.alice, {"temporary": True}, 201)[0]
        state = self.app.accounts["alice"]
        attachment = {"name": "notes.txt", "type": "text/plain", "text": "Alice attachment"}
        runs = [state.store.start(saved["id"], {"content": "Alice message", "attachments": [attachment]}, {}),
                state.temporary.store.start(temp["id"], {"content": "Alice temporary prompt"}, {})]
        self.assertEqual(self.request("GET", f"/account/alice/api/chats/{saved['id']}/export", self.alice)[0]
                         ["messages"][0]["attachments"], [attachment])
        self.request("POST", "/account/alice/api/workspace/file", self.alice,
                     {"path": "notes.txt", "content": "Alice file", "revision": 0})
        preview = self.request("POST", "/account/alice/api/previews", self.alice, {"html": "Alice preview"})[0]["url"]
        self.assertIn(b"Alice preview", self.request("GET", preview, self.alice)[0])
        for username, cookie in (("operator", self.owner), ("bob", self.bob)):
            prefix = f"/account/{username}/api"
            self.request("POST", prefix + "/import", cookie, {"version": 1, "messages": [],
                         "compacted_from": {"id": saved["id"], "leaf": "foreign"}}, status=404)
            self.assertEqual(self.request("GET", prefix + "/chats", cookie)[0], {"chats": []})
            self.assertEqual(self.request("POST", prefix + "/chats/search", cookie,
                                          {"query": "Alice", "archived": False})[0], {"chats": []})
            self.assertEqual(self.request("GET", prefix + "/chats/run-status", cookie)[0], {"chats": []})
            for chat in (saved, temp):
                self.request("GET", prefix + "/chats/" + chat["id"], cookie, status=404)
                self.request("POST", prefix + "/chats/" + chat["id"] + "/context-size", cookie,
                             {"leaf": "foreign", "original": True}, status=404)
            for run in runs:
                route = prefix + "/runs/" + run["id"]
                self.request("GET", route + "/events", cookie, status=404)
                self.request("POST", route + "/cancel", cookie, {}, 404)
                self.request("POST", route + "/approve", cookie, {"call_id": "tool", "allow": True}, 404)
            self.request("GET", prefix + "/workspace/file?path=notes.txt", cookie, status=404)
            self.request("GET", preview, cookie, status=401)
            self.request("GET", preview.replace("/alice/", f"/{username}/"), cookie, status=404)
        self.assertTrue((self.root / "chat.sqlite3").is_file())
        self.assertTrue((self.root / "accounts" / "user-alice" / "chat.sqlite3").is_file())

    def test_compacted_history_stays_in_the_signed_in_account(self):
        from test_engine import FakeUpstream as Model, tool_event, text_event
        model = self.start_server(ThreadingHTTPServer(("127.0.0.1", 0), Model))
        state = self.app.accounts["alice"]
        state.engine.upstream = f"http://127.0.0.1:{model.server_address[1]}"
        base = "/account/alice/api"
        original = {"version": 1, "chat": {"active_leaf": "b"}, "messages": [
            {"id": "a", "role": "user", "content": "Write a haiku"},
            {"id": "b", "role": "assistant", "parent_id": "a", "content": "Alice's private verse"}]}
        source = self.request("POST", base + "/import", self.alice, original, 201)[0]
        compact = {"version": 1, "chat": {"active_leaf": "c"},
                   "messages": [{"id": "c", "role": "user", "content": "We discussed poetry."}],
                   "compacted_from": {"id": source["id"], "leaf": source["active_leaf"]}}
        copy = self.request("POST", base + "/import", self.alice, compact, 201)[0]
        for account, cookie in (("operator", self.owner), ("bob", self.bob)):
            prefix = f"/account/{account}/api"
            self.request("POST", prefix + "/import", cookie, compact, 404)
            self.request("GET", prefix + "/chats/" + copy["id"], cookie, status=404)
            self.assertEqual(self.request("GET", prefix + "/chats", cookie)[0]["chats"], [])
        self.addCleanup(setattr, Model, "replies", Model.replies)
        self.addCleanup(setattr, Model, "requests", Model.requests)
        Model.replies = [[tool_event(name="search_chat_history", arguments='{"query":"haiku","order":"first"}')],
                         [text_event("Found the poem.")]]
        Model.requests = []
        path = base + "/chats/" + copy["id"]
        payload = {"content": "Find the first poem.",
                   "settings": {"model": "test-model", "tools": ["search_chat_history"]}}
        run = self.request("POST", path + "/runs", self.alice, payload, 201)[0]["run"]
        self.request("GET", base + "/runs/" + run["id"] + "/events", self.alice)
        self.assertEqual(len(Model.requests), 2)
        self.assertNotIn("Alice's private verse", str(Model.requests[0]))
        result = Model.requests[-1]["messages"][-1]
        self.assertEqual(result["role"], "tool")
        self.assertIn("Alice's private verse", result["content"])
        self.assertNotIn("compacted_from", self.request("GET", path + "/export", self.alice)[0]["chat"])

    def test_member_thinking_options_follow_the_account_route(self):
        for key in ("created", "renderings", "posts"):
            self.addCleanup(setattr, FakeUpstream, key, getattr(FakeUpstream, key))
        FakeUpstream.posts = []
        FakeUpstream.created = 1
        FakeUpstream.renderings = {None: [1, 2], False: [1, 3], True: [1, 2],
                                   "low": [1, 4], "medium": [1, 4], "xhigh": [1, 2]}
        path = "/account/alice/api/chat-thinking?model=test-model"
        for _ in range(2):
            data, _ = self.request("GET", path, self.alice)
            self.assertEqual(data, {"options": ["off", "on", "low", "xhigh"]})
        self.assertEqual(len(FakeUpstream.posts), 6)

    def test_member_permissions_apply_to_direct_requests(self):
        base = "/account/alice"
        config = self.request("GET", base + "/api/config", self.alice)[0]
        self.assertEqual(config["account"]["role"], "member")
        self.assertFalse(config["monitor"]["enabled"])
        self.assertFalse(config["workspace"]["enabled"])
        self.assertFalse(config["permissions"]["restore_database"])
        self.assertEqual({tool["name"] for tool in config["tools"]},
                         {"workspace_list", "workspace_read", "workspace_write"})
        for path in ("/monitor/view", "/api/monitor/history?after=0", "/api/monitor/stream", "/api/features"):
            self.request("GET", base + path, self.alice, status=403)
        for path in ("/api/restore", "/api/features/pdf-reader/install", "/api/workspace/jobs"):
            self.request("POST", base + path, self.alice, {}, 403)
        self.request("POST", base + "/api/tools/test", self.alice, {"server": "mcp:operator"}, 404)
        self.request("POST", base + "/api/tools/test", self.alice, {"server": "mcp:search"}, 404)
        bob = self.request("GET", "/account/bob/api/config", self.bob)[0]
        self.assertEqual({tool["name"] for tool in bob["tools"] if tool["connection"].startswith("mcp:")},
                         {"search__lookup"})
        self.request("POST", "/account/bob/api/tools/test", self.bob, {"server": "mcp:operator"}, 404)
        self.assertIn(b'data-api-root="/account/operator/api/monitor"',
                      self.request("GET", "/account/operator/monitor/view", self.owner)[0])
        self.request("GET", "/account/operator/api/monitor/history?after=0", self.owner)

    def test_switched_cookie_cannot_replay_stale_writes_or_continue_old_run_stream(self):
        state = self.app.accounts["alice"]
        chat = state.store.create_chat({"title": "Alice active run"})
        run = state.store.start(chat["id"], {"content": "Alice prompt"}, {})
        with closing(self.connection()) as client:
            client.request("GET", f"/account/alice/api/runs/{run['id']}/events", headers={"Cookie": self.alice})
            stream = client.getresponse()
            self.assertEqual(stream.status, 200)
            self.assertIn(b"id: ", stream.readline())
            switched = self.login("bob", previous=self.alice)
            state.store.publish(run["id"], "delta",
                                {"message_id": run["message_id"], "content": "after account switch"})
            self.assertNotIn(b"after account switch", stream.read())
        self.assertFalse(self.request("GET", "/api/session", self.alice)[0]["authenticated"])
        self.assertEqual(self.request("GET", "/api/session", switched)[0]["username"], "bob")
        self.request("POST", "/account/alice/api/chats", switched, {"title": "stale write"}, 401)
        self.request("POST", "/api/chats", switched, {"title": "unscoped write"}, 401)
        self.request("POST", "/account/alice/api/logout", switched, {}, 401)
        self.assertEqual(self.request("GET", "/account/bob/api/chats", switched)[0], {"chats": []})
        self.assertEqual(self.request("GET", "/api/session", self.bob)[0]["username"], "bob")
