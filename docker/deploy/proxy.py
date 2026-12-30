"""The way out of a browser's pages: an HTTP proxy that connects to public internet addresses alone, never to one its host holds itself, and with --no-google to none by a Google name."""

import contextlib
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
# The hops a machine beside the proxy answers within: 1 reaches the Docker host itself, and a port another container of it publishes is one forward further.
# So 2 is the least that covers this host on any network, and more could meet a provider's own machines.
NEAR = 2
# Where so many addresses answered so near and none was further, the network itself answers for every address.
ALL_NEAR = 5
REFUSED = b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
DROPPED = ("proxy-connection", "proxy-authorization", "connection", "keep-alive")
# Google's names, each refused with the names under it, from https://www.google.com/supported_domains for google.<country>.
# The other names are those that https://knowledge.workspace.google.com/admin/security/firewall-and-proxy-settings lists, Google's two top-level domains and its ad, analytics, AMP, captcha, code, short-link, update and video domains.
GOOGLE_COUNTRIES = """
com ad ae com.af com.ag al am co.ao com.ar as at com.au az ba com.bd be bf bg com.bh bi bj com.bn com.bo com.br bs bt
co.bw by com.bz ca cd cf cg ch ci co.ck cl cm cn com.co co.cr com.cu cv com.cy cz de dj dk dm com.do dz com.ec ee
com.eg es com.et fi com.fj fm fr ga ge gg com.gh com.gi gl gm gr com.gt gy com.hk hn hr ht hu co.id ie co.il im co.in
iq is it je com.jm jo co.jp co.ke com.kh ki kg co.kr com.kw kz la com.lb li lk co.ls lt lu lv com.ly co.ma md me mg mk
ml com.mm mn com.mt mu mv mw com.mx com.my co.mz com.na com.ng com.ni ne nl no com.np nr nu co.nz com.om com.pa com.pe
com.pg com.ph com.pk pl pn com.pr ps pt com.py com.qa ro ru rw com.sa com.sb sc se com.sg sh si sk com.sl sn so sm sr
st com.sv td tg co.th com.tj tl tm tn to com.tr tt com.tw co.tz com.ua co.ug co.uk com.uy co.uz com.vc co.ve co.vi
com.vn vu ws rs co.za co.zm co.zw cat
"""
GOOGLE = frozenset(["google." + country for country in GOOGLE_COUNTRIES.split()] + """
google goog googleapis.com googleusercontent.com googlesyndication.com googleadservices.com googletagmanager.com googletagservices.com
google-analytics.com googlevideo.com googledrive.com googlegroups.com googlemail.com gmail.com gstatic.com ggpht.com gvt1.com gvt2.com
gvt3.com doubleclick.net 2mdn.net app-measurement.com ampproject.org ampproject.net recaptcha.net youtube.com youtube-nocookie.com
youtu.be ytimg.com withgoogle.com goo.gl g.co 1e100.net google.org google.net googlesource.com googlecode.com googleblog.com
googleoptimize.com googlezip.net""".split())


def google(host):
    """Whether a host name is Google's: one of GOOGLE's names or a name under one, as in www.google.co.uk or pki.goog; an IP address is not."""
    labels = host.lower().rstrip(".").split(".")
    return any(".".join(labels[i:]) in GOOGLE for i in range(len(labels)))


def resolve(host, port):
    """The addresses of a host, or none when any of them is not public, so a name cannot mix in a private one."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return []
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    return addresses if addresses and all(public_address(a) for a in addresses) else []


def knock(address, port):
    """A connection begun to an address over NEAR hops, which only a machine beside the proxy answers."""
    v6 = ":" in address
    probe = socket.socket(socket.AF_INET6 if v6 else socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(*((socket.IPPROTO_IPV6, socket.IPV6_UNICAST_HOPS) if v6 else (socket.IPPROTO_IP, socket.IP_TTL)), NEAR)
        probe.setblocking(False)
        probe.connect_ex((address, port))
    except BaseException:
        probe.close()
        raise
    return probe


def answered(probe):
    """Whether the machine behind a knock took the connection; a router that sends no word of the spent hops costs the wait.
    A knock whose first packet is lost counts as unanswered, since the next goes out after about a second; none is lost on the way to the host itself."""
    with selectors.DefaultSelector() as selector:
        selector.register(probe, selectors.EVENT_WRITE)
        if not selector.select(0.05):
            return False
    # A connection that failed is writable too, but has no machine at its other end.
    with contextlib.suppress(OSError):
        return bool(probe.getpeername())
    return False


class Neighbours:
    """The addresses refused for answering a knock, each told once on stderr, since a reader that cannot open a page does not say why."""

    def __init__(self):
        self.lock, self.near, self.further = threading.Lock(), set(), False

    def refuse(self, address):
        with self.lock:
            if address in self.near or not self.further and len(self.near) >= ALL_NEAR:
                return
            self.near.add(address)
            print(f"page proxy: refused {address}, which answered within {NEAR} hops, so it is this host, a machine beside it or its router", file=sys.stderr, flush=True)
            if not self.further and len(self.near) == ALL_NEAR:
                print(f"page proxy: the first {ALL_NEAR} addresses all answered within {NEAR} hops, so this network answers for every address and pages cannot be read here", file=sys.stderr, flush=True)

    def passed(self):
        self.further = True


neighbours = Neighbours()


def connect(host, port):
    # The connection goes to the checked address itself, so a second lookup cannot lead elsewhere.
    if port not in PORTS:
        return None
    for address in resolve(host, port):
        # The host's own public address looks like any other, so a knock sent first tells how near it is.
        with contextlib.suppress(OSError), knock(address, port) as probe:
            upstream = socket.create_connection((address, port), timeout=10)
            if not answered(probe):
                neighbours.passed()
                return upstream
            upstream.close()
            neighbours.refuse(address)
            return None
    return None


def body_length(lines):
    """The length of the body behind a request's head, or None where the head does not tell it as one number or a site may split its lines otherwise; a browser sends no such head."""
    if any(line[:1] in (" ", "\t") or "\r" in line or "\n" in line for line in lines):
        return None
    told = [(name.strip().lower(), value.strip()) for name, _, value in (line.partition(":") for line in lines[1:])]
    lengths = [value for name, value in told if name == "content-length"]
    if any(name == "transfer-encoding" for name, _ in told) or len(lengths) > 1:
        return None
    if not lengths:
        return 0
    return int(lengths[0]) if lengths[0].isascii() and lengths[0].isdigit() else None


def relay(client, upstream, left=None):
    """Passes bytes both ways until one side ends; left bounds the client's bytes, and one more ends the connection."""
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
                if left is not None and key.fileobj is client:
                    left -= len(data)
                    if left < 0:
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
        left = None
        if method == "CONNECT":
            host, _, port = target.rpartition(":")
            upstream = self.server.open(host.strip("[]"), int(port)) if port.isdigit() else None
            if upstream is None:
                client.sendall(REFUSED)
                return
            client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        else:
            url = urlsplit(target)
            if url.scheme != "http" or not url.hostname or url.username is not None:
                return
            # Only this request's address is checked, so nothing behind its body goes on: a browser sends its next request on a connection of its own.
            length = body_length([line] + fields)
            if length is None or len(rest) > length:
                return
            left = length - len(rest)
            # A refused plain request gets no answer, so the browser reports a failed load rather than showing a page.
            upstream = self.server.open(url.hostname, url.port or 80)
            if upstream is None:
                return
            kept = [f for f in fields if f.partition(":")[0].strip().lower() not in DROPPED]
            path = (url.path or "/") + ("?" + url.query if url.query else "")
            head = "\r\n".join([" ".join((method, path, version))] + kept + ["Connection: close"]).encode("latin-1")
            upstream.sendall(head + b"\r\n\r\n")
        with upstream:
            if rest:
                upstream.sendall(rest)
            relay(client, upstream, left)


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, browser="", refused=None):
        super().__init__(address, Proxy)
        self.browser, self.refused = browser, refused
        self.slots = threading.BoundedSemaphore(64)

    def open(self, host, port):
        return None if self.refused and self.refused(host) else connect(host, port)

    def allowed(self, peer):
        # Only the browser it serves may use the proxy, not the Docker host on the shared network.
        if not self.browser:
            return True
        try:
            return peer in {info[4][0] for info in socket.getaddrinfo(self.browser, None)}
        except OSError:
            return False


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--no-google"]):
        sys.exit("The proxy needs the name of the browser it serves, and --no-google to refuse Google's names")
    with Server(("0.0.0.0", 3128), sys.argv[1], google if sys.argv[2:] else None) as server:
        server.serve_forever()
