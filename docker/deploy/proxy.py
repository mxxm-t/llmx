"""The page reader's only way out: an HTTP proxy that connects to public internet addresses alone."""

import selectors
import socket
import socketserver
import sys
import threading
import time
from urllib.parse import urlsplit

from search import public_address


PORTS = (80, 443)
# A page read takes at most 20 seconds, so no connection outlives these bounds.
IDLE = 30
LIFETIME = 120
LIMIT = 64 * 1024 * 1024
HEAD = 16384
REFUSED = b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
DROPPED = ("proxy-connection", "proxy-authorization", "connection", "keep-alive")


def resolve(host, port):
    """The addresses of a host, or none when any of them is not public, so a name cannot mix in a private one."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return []
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    return addresses if addresses and all(public_address(a) for a in addresses) else []


def connect(host, port):
    # The connection goes to the checked address itself, so a second lookup cannot lead elsewhere.
    if port not in PORTS:
        return None
    for address in resolve(host, port):
        try:
            return socket.create_connection((address, port), timeout=10)
        except OSError:
            continue
    return None


def relay(client, upstream):
    ends = time.monotonic() + LIFETIME
    moved = 0
    with selectors.DefaultSelector() as selector:
        selector.register(client, selectors.EVENT_READ, upstream)
        selector.register(upstream, selectors.EVENT_READ, client)
        while moved < LIMIT and time.monotonic() < ends:
            ready = selector.select(timeout=min(IDLE, max(0.1, ends - time.monotonic())))
            if not ready:
                return
            for key, _ in ready:
                data = key.fileobj.recv(65536)
                if not data:
                    return
                key.data.sendall(data)
                moved += len(data)


class Proxy(socketserver.BaseRequestHandler):
    def handle(self):
        client = self.request
        client.settimeout(IDLE)
        if not self.server.allowed(self.client_address[0]) or not self.server.slots.acquire(blocking=False):
            return
        try:
            self.serve(client)
        except (OSError, ValueError, UnicodeError):
            pass
        finally:
            self.server.slots.release()

    def serve(self, client):
        buffer = b""
        while b"\r\n\r\n" not in buffer:
            chunk = client.recv(4096)
            if not chunk or len(buffer) > HEAD:
                return
            buffer += chunk
        head, _, rest = buffer.partition(b"\r\n\r\n")
        line, *fields = head.decode("latin-1").split("\r\n")
        method, target, version = line.split(" ")
        if method == "CONNECT":
            host, _, port = target.rpartition(":")
            upstream = connect(host.strip("[]"), int(port)) if port.isdigit() else None
            if upstream is None:
                client.sendall(REFUSED)
                return
            client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        else:
            url = urlsplit(target)
            if url.scheme != "http" or not url.hostname or url.username is not None:
                return
            # A refused plain request gets no answer, so the browser reports a failed load rather than showing a page.
            upstream = connect(url.hostname, url.port or 80)
            if upstream is None:
                return
            kept = [f for f in fields if f.partition(":")[0].strip().lower() not in DROPPED]
            path = (url.path or "/") + ("?" + url.query if url.query else "")
            head = "\r\n".join([" ".join((method, path, version))] + kept + ["Connection: close"]).encode("latin-1")
            upstream.sendall(head + b"\r\n\r\n")
        with upstream:
            if rest:
                upstream.sendall(rest)
            relay(client, upstream)


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, browser=""):
        super().__init__(address, Proxy)
        self.browser = browser
        self.slots = threading.BoundedSemaphore(64)

    def allowed(self, peer):
        # Only the page reader's browser may use the proxy, not the Docker host on the shared network.
        if not self.browser:
            return True
        try:
            return peer in {info[4][0] for info in socket.getaddrinfo(self.browser, None)}
        except OSError:
            return False


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("The proxy needs the name of the browser it serves")
    with Server(("0.0.0.0", 3128), sys.argv[1]) as server:
        server.serve_forever()
