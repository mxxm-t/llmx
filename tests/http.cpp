// The HTTP layer of docs/SERVER.md step 1: a listener on a system-chosen port served from a thread, requests sent with the layer's own client (docs/TESTS.md).
// The hosted TSan job runs it under ThreadSanitizer, which sees the socket read by accept on one thread and closed on another.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "server/http.hpp"

namespace http {

// The client side: one request, the whole response read to the end, chunked bodies decoded.
// Returns the status; `chunks` receives each chunk as it arrived when the reply was chunked, so a test can see where the server split the stream; `on_read` is given all received so far after each read.
int fetch(const std::string& host, uint16_t port, const std::string& method, const std::string& path,
                 const std::string& body, std::string& out, std::vector<std::string>* chunks = nullptr,
                 void (*on_read)(const std::string&) = nullptr,
                 const std::string& content_type = "application/json") {
    platform_init();
    const Socket s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == kInvalid) throw std::runtime_error("http: socket failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::connect(s, (const sockaddr*)&addr, sizeof(addr)) != 0) {
        close_socket(s);
        throw std::runtime_error("http: connect failed");
    }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\nConnection: close\r\n";
    if (!body.empty()) req += "Content-Type: " + content_type + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    req += "\r\n" + body;
    size_t off = 0;
    while (off < req.size()) {
        const int n = (int)::send(s, req.data() + off, (int)(req.size() - off), kSendFlags);
        if (n <= 0) { close_socket(s); throw std::runtime_error("http: send failed"); }
        off += (size_t)n;
    }
    std::string raw;
    char buf[16384];
    for (;;) {
        const int n = (int)::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
        if (on_read) on_read(raw);
    }
    close_socket(s);
    const size_t head_end = raw.find("\r\n\r\n");
    if (head_end == std::string::npos) throw std::runtime_error("http: no response head");
    const std::string head = raw.substr(0, head_end);
    const int status = std::atoi(head.c_str() + 9);
    std::string lower = head;
    for (auto& c : lower) c = (char)std::tolower((unsigned char)c);
    const std::string payload = raw.substr(head_end + 4);
    out.clear();
    if (lower.find("transfer-encoding: chunked") != std::string::npos) {
        size_t pos = 0;
        for (;;) {
            const size_t line_end = payload.find("\r\n", pos);
            if (line_end == std::string::npos) throw std::runtime_error("http: truncated chunked body");
            const size_t size = std::strtoull(payload.substr(pos, line_end - pos).c_str(), nullptr, 16);
            pos = line_end + 2;
            if (size == 0) break;
            if (pos + size > payload.size()) throw std::runtime_error("http: truncated chunk");
            const std::string chunk = payload.substr(pos, size);
            if (chunks) chunks->push_back(chunk);
            out += chunk;
            pos += size + 2;
        }
    } else {
        out = payload;
    }
    return status;
}

} // namespace http

namespace {
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

std::atomic<int> departures{0};
// Clients that stopped reading while the server streamed to them, each seen as gone within the send timeout.
std::atomic<int> drowned{0};

// The events of a stepped stream its client has read so far; each ends with an empty line, which nothing else in the response does.
std::atomic<int> events_read{0};
void count_events(const std::string& raw) {
    int n = 0;
    for (size_t at = raw.find("\n\n"); at != std::string::npos; at = raw.find("\n\n", at + 2)) ++n;
    events_read = n;
}
// Whether the client read `n` events within 5 seconds.
bool client_read(int n) {
    for (int i = 0; i < 5000 && events_read < n; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return events_read >= n;
}

http::Socket connect_to(uint16_t port) {
    http::platform_init();
    const http::Socket s = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    require(::connect(s, (const sockaddr*)&addr, sizeof(addr)) == 0, "connect");
    return s;
}

void serve_one(http::Connection& c) {
    http::Request req;
    int status = 0;
    http::Limits limits;
    limits.max_body_bytes = 1024;
    // Short deadlines, so a client that sends nothing, half a body or reads nothing is refused within the test's seconds.
    limits.head_ms = std::chrono::milliseconds(300);
    limits.body_ms = std::chrono::milliseconds(300);
    limits.body_ms_per_mib = std::chrono::milliseconds(0);
    limits.send_ms = std::chrono::milliseconds(300);
    if (!c.read_head(req, limits, status) || !c.read_body(req, limits, status)) {
        if (status) c.respond(status, "text/plain", http::reason(status));
        return;
    }
    if (req.method == "GET" && req.path == "/ping") {
        c.respond(200, "text/plain", "pong " + req.query);
    } else if (req.method == "POST" && req.path == "/echo") {
        c.respond(200, req.headers["content-type"], req.body);
    } else if (req.method == "GET" && req.path == "/stream") {
        c.begin_stream(200, "text/event-stream");
        // Three chunks; the second and third split a two-byte character's neighbourhood only at chunk edges, never inside a character.
        // Stepped, each waits until the client has read the one before, so a chunk the server holds back ends the stream short.
        const bool stepped = req.query == "stepped";
        int written = 0;
        for (const char* event : {"data: one\n\n", "data: tw\xc3\xb6\n\n", "data: [DONE]\n\n"}) {
            c.write_chunk(event);
            if (stepped && !client_read(++written)) break;
        }
        c.end_stream();
    } else if (req.method == "GET" && req.path == "/respond-in-stream") {
        // A second head would land inside the chunked body, so respond refuses and the stream carries on.
        c.begin_stream(200, "text/plain");
        bool refused = false;
        try { c.respond(500, "text/plain", "late"); } catch (const std::logic_error&) { refused = true; }
        c.write_chunk(refused ? "refused" : "sent");
        c.end_stream();
    } else if (req.method == "GET" && req.path == "/urgent") {
        // The client sent one urgent byte after its request and waits; the look at it must neither take that byte for normal data and wait for more nor take the client as gone.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        c.respond(200, "text/plain", c.peer_closed() ? "closed" : "open");
    } else if (req.method == "GET" && req.path == "/linger") {
        // The client waits for this answer, so it is open here; then it leaves, which the connection must see without reading.
        c.respond(200, "text/plain", c.peer_closed() ? "closed" : "open");
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!c.peer_closed()) {
            require(std::chrono::steady_clock::now() < until, "a departed client not seen");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        // A write to it fails once the client's end has refused what the first write sent, and throws ClientGone, which a server answers with nothing.
        for (;;) {
            try { c.write_chunk("late"); } catch (const http::ClientGone&) { break; }
            require(std::chrono::steady_clock::now() < until, "a write to a departed client did not fail");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ++departures;
    } else if (req.method == "GET" && req.path == "/drown") {
        // The client reads nothing: once its buffers are full a write must fail within the send timeout rather than block for ever, and throw ClientGone.
        c.begin_stream(200, "text/plain");
        const std::string chunk(64 * 1024, 'd');
        const auto began = std::chrono::steady_clock::now();
        for (size_t written = 0; written < size_t(256) << 20; written += chunk.size()) {
            try { c.write_chunk(chunk); } catch (const http::ClientGone&) { ++drowned; break; }
            require(std::chrono::steady_clock::now() - began < std::chrono::seconds(10), "a write to a client that reads nothing did not fail");
        }
    } else {
        c.respond(404, "text/plain", "no such route");
    }
}

// A connection closed by Lingering::finish: the whole reply reaches a client that sent more than its request and reads late, and a client that stays or sends without end holds nothing past the bounds.
void check_finish() {
    http::Listener listener("127.0.0.1", 0);
    http::Lingering closing(4);
    const std::string get = "GET / HTTP/1.1\r\n\r\n";
    // One client's request read by the server's side, and `extra` sent after it.
    const auto accepted = [&](http::Socket& s, const std::string& extra) {
        s = connect_to(listener.port());
        ::send(s, get.data(), (int)get.size(), http::kSendFlags);
        http::Connection c = listener.accept();
        http::Request req;
        int status = 0;
        require(c.read_head(req, http::Limits{}, status), "the request of a connection to finish");
        for (size_t off = 0; off < extra.size();) {
            const int n = (int)::send(s, extra.data() + off, (int)(extra.size() - off), http::kSendFlags);
            require(n > 0, "bytes sent after a request");
            off += (size_t)n;
        }
        return c;
    };
    using clock = std::chrono::steady_clock;
    {
        http::Socket s;
        http::Connection c = accepted(s, std::string(32 * 1024, 'x'));
        const std::string body(1 << 20, 'r');
        std::string raw;
        int last = 1;
        std::thread reader([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            char buf[16384];
            while ((last = (int)::recv(s, buf, sizeof(buf), 0)) > 0) raw.append(buf, (size_t)last);
        });
        c.respond(200, "text/plain", body);
        closing.finish(std::move(c), http::Limits{});
        reader.join();
        http::close_socket(s);
        require(last == 0 && raw.size() > body.size() && raw.compare(raw.size() - body.size(), body.size(), body) == 0,
                "a client that sent bytes after its request did not get its whole reply and the end of the stream");
    }
    // The client reads its reply and sends `piece` every `step` until the server's close refuses it: how long that took.
    const auto refused_after = [&](const http::Limits& limits, const std::string& piece, std::chrono::milliseconds step) {
        http::Socket s;
        http::Connection c = accepted(s, "");
        c.respond(200, "text/plain", "whole");
        const auto began = clock::now();
        closing.finish(std::move(c), limits);
        require(clock::now() - began < std::chrono::seconds(1), "finish waited for its client");
        std::string raw;
        char buf[512];
        for (int n; (n = (int)::recv(s, buf, sizeof(buf), 0)) > 0;) raw.append(buf, (size_t)n);
        require(raw.size() > 5 && raw.compare(raw.size() - 5, 5, "whole") == 0, "the reply of a client that stays");
        while (::send(s, piece.data(), (int)piece.size(), http::kSendFlags) > 0) {
            require(clock::now() - began < std::chrono::seconds(20), "a client that stays was not closed");
            std::this_thread::sleep_for(step);
        }
        const auto took = clock::now() - began;
        http::close_socket(s);
        return took;
    };
    // A client that pauses for longer than the linger is closed by its pause, long before the drain's bound.
    http::Limits timed;
    timed.linger_ms = std::chrono::milliseconds(300);
    const auto paused = refused_after(timed, "x", std::chrono::milliseconds(900));
    require(paused >= timed.linger_ms && paused < std::chrono::seconds(10), "a client that pauses was not closed at the linger's end");
    // One that drips a byte at a time never pauses that long, so the drain's bound closes it.
    http::Limits dripped;
    dripped.body_ms = std::chrono::milliseconds(300);
    require(refused_after(dripped, "x", std::chrono::milliseconds(10)) < std::chrono::seconds(10), "a client that drips was not closed at the drain's bound");
    http::Limits counted;
    counted.linger_ms = std::chrono::seconds(60);
    counted.linger_bytes = 1 << 20;
    refused_after(counted, std::string(16 * 1024, 'x'), std::chrono::milliseconds(0));
}

// A request refused on its head whose 32 MiB come for longer than linger_ms without a pause of that length: the client sends its whole body, then reads its status and the end of the stream.
void check_refused_slow_body() {
    http::Listener listener("127.0.0.1", 0);
    http::Lingering closing(4);
    const http::Limits limits;
    const std::string piece(128 * 1024, 'z');
    const int pieces = 256;
    const auto pause = limits.linger_ms * 3 / 2 / pieces;
    const http::Socket s = connect_to(listener.port());
    const std::string head = "POST /echo HTTP/1.1\r\nContent-Length: " + std::to_string(piece.size() * pieces) + "\r\n\r\n";
    ::send(s, head.data(), (int)head.size(), http::kSendFlags);
    http::Connection c = listener.accept();
    http::Request req;
    int status = 0;
    require(c.read_head(req, limits, status), "the head of a request with a slow body");
    c.respond(401, "text/plain", "no");
    const auto began = std::chrono::steady_clock::now();
    closing.finish(std::move(c), limits);
    size_t sent = 0;
    for (bool open = true; open && sent < piece.size() * pieces; std::this_thread::sleep_for(pause)) {
        for (size_t off = 0; open && off < piece.size();) {
            const int n = (int)::send(s, piece.data() + off, (int)(piece.size() - off), http::kSendFlags);
            open = n > 0;
            if (open) off += (size_t)n;
        }
        if (open) sent += piece.size();
    }
    const auto took = std::chrono::steady_clock::now() - began;
    std::string raw;
    char buf[512];
    int last;
    while ((last = (int)::recv(s, buf, sizeof(buf), 0)) > 0) raw.append(buf, (size_t)last);
    http::close_socket(s);
    require(sent == piece.size() * pieces, ("a client refused with a slow body could send only " + std::to_string(sent) + " bytes of its 32 MiB before the close, in " + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(took).count()) + " ms").c_str());
    require(took > limits.linger_ms, "the slow body came within the linger, so this check shows nothing");
    require(last == 0 && raw.rfind("HTTP/1.1 401", 0) == 0, "a client refused with a slow body did not read its 401 and the end of the stream");
}

// Requests refused on their head while their bodies of 32 MiB still come, beside connections that stay: each client sends its whole body, then reads its status and the end of the stream.
void check_refused_bodies() {
    // A small fixed window and send buffer, which a drain that sleeps between its reads empties only once a sleep.
    const http::Socket on = ::socket(AF_INET, SOCK_STREAM, 0);
    const int window = 32 * 1024;
    ::setsockopt(on, SOL_SOCKET, SO_RCVBUF, (const char*)&window, sizeof(window));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
#if defined(_WIN32)
    int len = sizeof(addr);
#else
    socklen_t len = sizeof(addr);
#endif
    require(::bind(on, (const sockaddr*)&addr, sizeof(addr)) == 0 && ::listen(on, 16) == 0 && getsockname(on, (sockaddr*)&addr, &len) == 0, "a listener with a fixed window");
    const uint16_t port = ntohs(addr.sin_port);
    const auto accepted = [&] {
        const http::Socket c = ::accept(on, nullptr, nullptr);
        require(c != http::kInvalid && http::set_blocking(c, false), "a client of the listener with a fixed window");
        return http::Connection(c);
    };
    http::Lingering closing(16);
    http::Limits limits;
    limits.max_body_bytes = 40 << 20;
    limits.linger_ms = std::chrono::seconds(5);
    std::vector<http::Socket> stay;
    for (int i = 0; i < 8; ++i) {
        stay.push_back(connect_to(port));
        http::Connection c = accepted();
        c.respond(200, "text/plain", "whole");
        closing.finish(std::move(c), limits);
    }
    std::string raw[4];
    int last[4] = {1, 1, 1, 1};
    bool whole[4] = {};
    std::vector<std::thread> clients;
    const std::string body(32 << 20, 'y');
    for (int i = 0; i < 4; ++i) {
        const http::Socket s = connect_to(port);
        const int one = 1, unsent = 16 * 1024;
        ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
        ::setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char*)&unsent, sizeof(unsent));
        clients.emplace_back([&, s, i, unsent] {
            // Every second one announces more than the limit, so its refusal is the 413 of read_head.
            const std::string head = "POST /echo HTTP/1.1\r\nContent-Length: " + std::to_string(i % 2 ? limits.max_body_bytes + 1 : body.size()) + "\r\n\r\n";
            ::send(s, head.data(), (int)head.size(), http::kSendFlags);
            size_t off = 0;
            while (off < body.size()) {
                const int n = (int)::send(s, body.data() + off, (int)std::min(body.size() - off, size_t(unsent)), http::kSendFlags);
                if (n <= 0) break;
                off += (size_t)n;
            }
            whole[i] = off == body.size();
            char buf[512];
            while ((last[i] = (int)::recv(s, buf, sizeof(buf), 0)) > 0) raw[i].append(buf, (size_t)last[i]);
            http::close_socket(s);
        });
    }
    bool heads = true;
    for (int i = 0; i < 4; ++i) {
        http::Connection c = accepted();
        http::Request req;
        int status = 0;
        const bool read = c.read_head(req, limits, status);
        heads = heads && (read || status == 413);
        c.respond(read ? 401 : status, "text/plain", "no");
        closing.finish(std::move(c), limits);
    }
    for (std::thread& t : clients) t.join();
    for (const http::Socket s : stay) http::close_socket(s);
    http::close_socket(on);
    require(heads, "the heads of the requests to refuse");
    for (int i = 0; i < 4; ++i) {
        const char* want = i % 2 ? "HTTP/1.1 413" : "HTTP/1.1 401";
        require(whole[i], "a client refused with its body still coming could not send all 32 MiB before the close");
        require(last[i] == 0 && raw[i].rfind(want, 0) == 0, (std::string("a client refused with a body of 32 MiB still coming did not read ") + want + " and the end of the stream").c_str());
    }
}
}

int main() {
    try {
        check_finish();
        check_refused_bodies();
        check_refused_slow_body();
        http::Listener listener("127.0.0.1", 0);
        const uint16_t port = listener.port();
        require(port != 0, "no port assigned");
        std::atomic<int> served{0};
        http::Lingering closing(8);
        std::thread server([&] {
            for (;;) {
                http::Connection c = listener.accept();
                if (!c.open()) break;
                try { serve_one(c); } catch (const std::exception&) {}
                closing.finish(std::move(c), http::Limits{});
                ++served;
            }
        });
        // A failed check throws before the join below; closing and joining here lets it print its message instead of std::terminate.
        struct Joined {
            http::Listener& listener;
            std::thread& thread;
            ~Joined() {
                if (!thread.joinable()) return;
                listener.close();
                thread.join();
            }
        } joined{listener, server};

        std::string out;
        require(http::fetch("127.0.0.1", port, "GET", "/ping?x=1", "", out) == 200 && out == "pong x=1",
                "GET /ping");
        require(http::fetch("127.0.0.1", port, "POST", "/echo", "{\"a\":[1,2,3]}", out) == 200 &&
                out == "{\"a\":[1,2,3]}", "POST /echo");
        std::vector<std::string> chunks;
        const std::string events = "data: one\n\ndata: tw\xc3\xb6\n\ndata: [DONE]\n\n";
        require(http::fetch("127.0.0.1", port, "GET", "/stream?stepped", "", out, &chunks, count_events) == 200, "GET /stream?stepped");
        require(chunks.size() == 3 && chunks[1] == "data: tw\xc3\xb6\n\n" && out == events, "chunks as written, each read before the next is written");
        // Written back to back, chunks may be joined on the way by a program that inspects HTTP on this machine, so only the body is compared.
        require(http::fetch("127.0.0.1", port, "GET", "/stream", "", out) == 200 && out == events, "the body of a stream written back to back");
        require(http::fetch("127.0.0.1", port, "GET", "/respond-in-stream", "", out) == 200 && out == "refused",
                "a whole response refused inside a stream");
        require(http::fetch("127.0.0.1", port, "POST", "/echo", std::string(2048, 'x'), out) == 413,
                "oversized body refused");
        require(http::fetch("127.0.0.1", port, "GET", "/nowhere", "", out) == 404, "unknown route");
        // The lengths a head may give its body: digits, twice only where equal, and none for no body, whatever bytes follow.
        const std::pair<const char*, const char*> lengths[] = {
            {"Content-Length: 3\r\n", "200"}, {"Content-Length: 3\r\nContent-Length: 3\r\n", "200"}, {"", "200"},
            {"Content-Length: 3\r\nContent-Length: 2\r\n", "400"}, {"Content-Length: +3\r\n", "400"}, {"Content-Length: -3\r\n", "400"}, {"Content-Length:\r\n", "400"},
        };
        for (const auto& [lines, want] : lengths) {
            const http::Socket s = connect_to(port);
            const std::string asked = std::string("POST /echo HTTP/1.1\r\n") + lines + "\r\nabc";
            ::send(s, asked.data(), (int)asked.size(), http::kSendFlags);
            std::string raw;
            char buf[512];
            for (int n; (n = (int)::recv(s, buf, sizeof(buf), 0)) > 0;) raw.append(buf, (size_t)n);
            http::close_socket(s);
            const std::string echoed = raw.substr(std::min(raw.size(), raw.find("\r\n\r\n")));
            require(raw.rfind(std::string("HTTP/1.1 ") + want, 0) == 0 && (want[0] != '2' || echoed == (*lines ? "\r\n\r\nabc" : "\r\n\r\n")), (std::string("a body announced as ") + lines).c_str());
        }
        {
            // A malformed request line, by hand.
            const http::Socket s = connect_to(port);
            const std::string bad = "NOTHTTP\r\n\r\n";
            ::send(s, bad.data(), (int)bad.size(), 0);
            std::string raw;
            char buf[512];
            for (;;) {
                const int n = (int)::recv(s, buf, sizeof(buf), 0);
                if (n <= 0) break;
                raw.append(buf, (size_t)n);
            }
            http::close_socket(s);
            require(raw.rfind("HTTP/1.1 400", 0) == 0, "malformed request refused with 400");
        }
        {
            // A body past the limit, sent whole with its head before the client reads, as a client library sends: the 413 must arrive, which a close with the body unread would turn into a reset.
            const http::Socket s = connect_to(port);
            const std::string big = "POST /echo HTTP/1.1\r\nContent-Length: 1048576\r\n\r\n" + std::string(1 << 20, 'y');
            bool sent = true;
            for (size_t off = 0; sent && off < big.size();) {
                const int n = (int)::send(s, big.data() + off, (int)(big.size() - off), 0);
                if (n <= 0) sent = false;
                else off += (size_t)n;
            }
            std::string raw;
            char buf[512];
            for (;;) {
                const int n = (int)::recv(s, buf, sizeof(buf), 0);
                if (n <= 0) break;
                raw.append(buf, (size_t)n);
            }
            http::close_socket(s);
            require(sent && raw.rfind("HTTP/1.1 413", 0) == 0, "a body past the limit sent whole was not answered 413");
        }
        const http::Lingering::Answer full = [](http::Connection& c, const std::string&) { c.respond(503, "text/plain", "full"); };
        {
            // A refusal from a thread that cannot wait, handed to Lingering before the client has sent: the request then meets an open socket, so the client reads the 503 and an end of stream rather than a reset.
            http::Listener alone("127.0.0.1", 0);
            http::Lingering lingering(4);
            const http::Socket s = connect_to(alone.port());
            http::Connection c = alone.accept();
            require(c.open(), "the connection to refuse was not accepted");
            lingering.refuse(std::move(c), full, std::chrono::milliseconds(0), std::chrono::milliseconds(300));
            const std::string req = "GET /ping HTTP/1.1\r\n\r\n";
            require(::send(s, req.data(), (int)req.size(), 0) == (int)req.size(), "the request after the refusal was not sent");
            std::string raw;
            char buf[512];
            int n;
            while ((n = (int)::recv(s, buf, sizeof(buf), 0)) > 0) raw.append(buf, (size_t)n);
            http::close_socket(s);
            require(n == 0 && raw.rfind("HTTP/1.1 503", 0) == 0, "a refusal handed to Lingering was not read as 503 and an end of stream");
        }
        {
            // Lingering holds at most its limit: a refusal past it closes the oldest at once, so refused clients that hold their sockets cost no more than the limit's descriptors, while the newest still drains to its end of stream.
            http::Listener alone("127.0.0.1", 0);
            http::Lingering lingering(2);
            http::Socket clients[3];
            for (http::Socket& s : clients) {
                s = connect_to(alone.port());
                http::Connection c = alone.accept();
                require(c.open(), "a connection for the capped Lingering was not accepted");
                lingering.refuse(std::move(c), full, std::chrono::milliseconds(0), std::chrono::seconds(10));
            }
            const auto t0 = std::chrono::steady_clock::now();
            std::string raw;
            char buf[512];
            int n;
            while ((n = (int)::recv(clients[0], buf, sizeof(buf), 0)) > 0) raw.append(buf, (size_t)n);
            require(n == 0 && raw.rfind("HTTP/1.1 503", 0) == 0, "the oldest refusal past Lingering's limit was not read as 503 and an end of stream");
            require(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), "the oldest refusal past Lingering's limit was not closed at once");
            const std::string req = "GET /ping HTTP/1.1\r\n\r\n";
            require(::send(clients[2], req.data(), (int)req.size(), 0) == (int)req.size(), "the request after the capped refusal was not sent");
            ::shutdown(clients[2], http::kShutdownSend);
            raw.clear();
            while ((n = (int)::recv(clients[2], buf, sizeof(buf), 0)) > 0) raw.append(buf, (size_t)n);
            require(n == 0 && raw.rfind("HTTP/1.1 503", 0) == 0, "the newest refusal in a capped Lingering was not read as 503 and an end of stream");
            for (http::Socket s : clients) http::close_socket(s);
        }
        {
            // Lingering::refuse answers on its own thread with the request line's path, once the line has come or what of it came within the peek, cut at 2048 bytes, and then drains.
            const http::Lingering::Answer answer = [](http::Connection& c, const std::string& head) { c.respond(503, "text/plain", "[" + http::Connection::request_line(head).path + "]"); };
            const auto read_all = [](http::Socket s) {
                std::string raw;
                char buf[512];
                int n;
                while ((n = (int)::recv(s, buf, sizeof(buf), 0)) > 0) raw.append(buf, (size_t)n);
                return raw;
            };
            const auto ends = [](const std::string& raw, const std::string& body) { return raw.rfind("HTTP/1.1 503", 0) == 0 && raw.size() >= body.size() && raw.compare(raw.size() - body.size(), body.size(), body) == 0; };
            http::Listener alone("127.0.0.1", 0);
            const auto peek = std::chrono::milliseconds(100);
            const auto linger = std::chrono::seconds(5);
            const auto refused = [&](http::Lingering& lingering, const std::string& sent, std::chrono::milliseconds wait) {
                const http::Socket s = connect_to(alone.port());
                http::Connection c = alone.accept();
                require(c.open(), "a connection to refuse with its line was not accepted");
                if (!sent.empty()) require(::send(s, sent.data(), (int)sent.size(), 0) == (int)sent.size(), "the request before a refusal was not sent");
                lingering.refuse(std::move(c), answer, wait, linger);
                return s;
            };
            {
                http::Lingering lingering(4);
                const http::Socket s = refused(lingering, "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n", std::chrono::seconds(10));
                const auto t0 = std::chrono::steady_clock::now();
                const std::string raw = read_all(s);
                http::close_socket(s);
                require(ends(raw, "[/v1/models]") && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), ("a refusal whose line came was not answered at once with its path: " + raw.substr(0, 80)).c_str());
            }
            {
                // A silent client is answered with an empty head when the peek ends, long before the linger would close it.
                http::Lingering lingering(4);
                const auto t0 = std::chrono::steady_clock::now();
                const http::Socket s = refused(lingering, "", peek);
                const std::string raw = read_all(s);
                const auto took = std::chrono::steady_clock::now() - t0;
                http::close_socket(s);
                require(ends(raw, "[]") && took >= peek && took < linger - std::chrono::seconds(1), ("a silent refused client was not answered with an empty head between the peek and the linger: " + raw.substr(0, 80)).c_str());
            }
            {
                // A line cut short, or longer than the 2048 bytes a refusal reads, gives an empty path; the rest of a long one is drained, so the answer is not reset.
                http::Lingering lingering(4);
                const http::Socket cut = refused(lingering, "GET /v1/models HTTP/1.1", peek);
                const std::string cut_raw = read_all(cut);
                http::close_socket(cut);
                require(ends(cut_raw, "[]"), ("a refusal whose line was cut short did not give an empty path: " + cut_raw.substr(0, 80)).c_str());
                const http::Socket wide = refused(lingering, "GET /" + std::string(3000, 'a') + " HTTP/1.1\r\n\r\n", std::chrono::seconds(10));
                ::shutdown(wide, http::kShutdownSend);
                const std::string wide_raw = read_all(wide);
                http::close_socket(wide);
                require(ends(wide_raw, "[]"), ("a refusal whose line passed 2048 bytes did not give an empty path: " + wide_raw.substr(0, 80)).c_str());
            }
            {
                // With a limit of 2, a third refusal answers the oldest pending one at once and closes it, and the ones still pending when Lingering stops are answered as it stops.
                http::Socket clients[3];
                const auto t0 = std::chrono::steady_clock::now();
                {
                    http::Lingering lingering(2);
                    for (http::Socket& s : clients) s = refused(lingering, "", std::chrono::seconds(10));
                    const std::string oldest = read_all(clients[0]);
                    require(ends(oldest, "[]") && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), ("the oldest pending refusal past Lingering's limit was not answered at once: " + oldest.substr(0, 80)).c_str());
                }
                for (size_t i = 1; i < 3; ++i) {
                    const std::string raw = read_all(clients[i]);
                    require(ends(raw, "[]") && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), ("a refusal pending when Lingering stopped was not answered: " + raw.substr(0, 80)).c_str());
                }
                for (http::Socket s : clients) http::close_socket(s);
            }
        }
        {
            // A client that sends one urgent byte after its request and waits a few seconds at most for the answer, which must come at once and say open.
            const http::Socket s = connect_to(port);
            int one = 1;
            setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
#if defined(_WIN32)
            const DWORD wait = 5000;
#else
            const timeval wait{5, 0};
#endif
            setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*)&wait, sizeof(wait));
            const std::string get = "GET /urgent HTTP/1.1\r\n\r\n";
            ::send(s, get.data(), (int)get.size(), 0);
            ::send(s, "!", 1, MSG_OOB);
            std::string raw;
            char buf[512];
            while (raw.find("\r\n\r\n") == std::string::npos || raw.size() < raw.find("\r\n\r\n") + 8) {
                const int n = (int)::recv(s, buf, sizeof(buf), 0);
                if (n <= 0) break;
                raw.append(buf, (size_t)n);
            }
            http::close_socket(s);
            const size_t head = raw.find("\r\n\r\n");
            require(head != std::string::npos && raw.substr(head + 4, 4) == "open",
                    "a client that sent an urgent byte answered at once and seen as open");
        }
        {
            // A client that reads its answer without closing, then leaves; the server waits for the end of its stream rather than reading to it.
            const http::Socket s = connect_to(port);
            const std::string get = "GET /linger HTTP/1.1\r\n\r\n";
            ::send(s, get.data(), (int)get.size(), 0);
            std::string raw;
            char buf[512];
            while (raw.find("\r\n\r\n") == std::string::npos || raw.size() < raw.find("\r\n\r\n") + 8) {
                const int n = (int)::recv(s, buf, sizeof(buf), 0);
                require(n > 0, "the answer to /linger");
                raw.append(buf, (size_t)n);
            }
            http::close_socket(s);
            require(raw.substr(raw.find("\r\n\r\n") + 4, 4) == "open", "a waiting client seen as open");
        }
        // A client that sends nothing, and one that sends a head and only part of the body it announces: each is answered 408 within the head or body deadline and the connection closed.
        for (const char* partial : {"", "POST /echo HTTP/1.1\r\nContent-Length: 100\r\n\r\nten bytes!"}) {
            const http::Socket s = connect_to(port);
            if (*partial) ::send(s, partial, (int)std::strlen(partial), 0);
            const auto began = std::chrono::steady_clock::now();
            std::string raw;
            char buf[512];
            for (;;) {
                const int n = (int)::recv(s, buf, sizeof(buf), 0);
                if (n <= 0) break;
                raw.append(buf, (size_t)n);
            }
            http::close_socket(s);
            require(raw.rfind("HTTP/1.1 408", 0) == 0, *partial ? "a half-sent body answered 408" : "a client that sent nothing answered 408");
            require(std::chrono::steady_clock::now() - began < std::chrono::seconds(5), "the 408 did not come within the deadline");
        }
        {
            // A client that reads nothing of its stream: the server's write fails within the send timeout and the client leaves afterwards.
            const http::Socket s = connect_to(port);
            const std::string get = "GET /drown HTTP/1.1\r\n\r\n";
            ::send(s, get.data(), (int)get.size(), 0);
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            while (drowned.load() == 0) {
                require(std::chrono::steady_clock::now() < until, "a client that reads nothing was not seen as gone");
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            http::close_socket(s);
        }
        // Closed while the server thread may still be serving /linger, so its next accept can start after the close.
        listener.close();
        server.join();
        require(served.load() == 21, "every request served once");
        require(departures.load() == 1, "a departed client seen as closed and a write to it refused");
        require(drowned.load() == 1, "a client that reads nothing seen as gone once");
        {
            // A listener closed while its thread waits in accept, as a server with no client stops: that accept returns no connection within seconds, and so does any accept after it.
            http::Listener idle("127.0.0.1", 0);
            std::atomic<bool> started{false}, empty{false};
            std::thread waiter([&] {
                started = true;
                empty = !idle.accept().open();
            });
            while (!started.load()) std::this_thread::yield();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            const auto closed_at = std::chrono::steady_clock::now();
            idle.close();
            waiter.join();
            require(empty.load(), "an accept waiting when its listener closed gave a connection");
            require(std::chrono::steady_clock::now() - closed_at < std::chrono::seconds(5), "an accept waiting when its listener closed did not return");
            require(!idle.accept().open(), "an accept on a closed listener gave a connection");
        }
        std::cout << "http: listener, whole responses, a 3-chunk stream, a response refused inside a stream, 413 (also for a body sent whole), 400 and 404, a client with an urgent byte answered, a client seen leaving, "
                  << "408 for a silent client and a half-sent body, a client that reads nothing dropped, a refusal handed to Lingering read as 503 and an end of stream, a refusal past Lingering's limit closing the oldest at once, over " << served.load()
                  << " connections, and a listener closed while serving and while waiting\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "http: " << e.what() << "\n";
        return 1;
    }
}
