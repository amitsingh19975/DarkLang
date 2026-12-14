use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

fn make_temp_dir(prefix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("dark_{prefix}_{}_{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_dark(src: &str) {
    let dir = make_temp_dir("http");
    let main_dk = dir.join("main.dk");
    std::fs::write(&main_dk, src).expect("write main.dk");

    let dark = env!("CARGO_BIN_EXE_dark");
    let lib_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");

    for flag in ["--no-jit", "--jit-eager"] {
        let out = Command::new(dark)
            .arg(&main_dk)
            .arg("--run")
            .arg("main")
            .arg("--lib-dir")
            .arg(lib_dir)
            .arg(flag)
            .output()
            .expect("spawn dark");
        assert!(
            out.status.success(),
            "{flag} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

#[test]
fn http_cross_target_check_passes() {
    let dir = make_temp_dir("http_target");
    let main_dk = dir.join("main.dk");
    std::fs::write(
        &main_dk,
        r#"
use std.collections.Vec
http :: use std.http

main :: fn() {
    _ = http.Url.parse("http://127.0.0.1:8080/items?page=2")
    req := http.Request.get("/ping")
    buf := Vec(u8).new()
    http.serializeRequest(inout buf, req, "localhost")
    res := http.Response.ok("pong")
    http.serializeResponse(inout buf, res)
}
"#,
    )
    .expect("write main.dk");

    let dark = env!("CARGO_BIN_EXE_dark");
    let lib_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for target in [
        "wasm32-unknown-wasi",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "aarch64-apple-darwin",
    ] {
        let out = Command::new(dark)
            .arg(&main_dk)
            .arg("--check")
            .arg("--target")
            .arg(target)
            .arg("--lib-dir")
            .arg(lib_dir)
            .output()
            .expect("spawn dark --check");
        assert!(
            out.status.success(),
            "--check --target {target} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

#[test]
fn http_freestanding_types_url_and_headers_work() {
    run_dark(
        r#"
use std.core.assert.assert
use std.collections.Vec
use std.http.{ Method, StatusCode }
http :: use std.http

main :: fn() {
    // Method parsing
    assert(Method.parse("GET") is .some(.get))
    assert(Method.parse("POST") is .some(.post))
    assert(Method.parse("BOGUS").isNone())
    mDel := Method.delete
    assert(mDel.asStr() == "DELETE")

    // StatusCode helpers
    assert(StatusCode.ok().isSuccess())
    assert(StatusCode.notFound().isClientError())
    assert(StatusCode.internalServerError().isServerError())
    assert(StatusCode.ok().reasonPhrase() == "OK")

    // Case-insensitive Headers
    h := http.Headers.new()
    h.set("Content-Type", "application/json")
    assert(h.get("content-type") is .some(v) && v == "application/json")
    assert(h.contains("CONTENT-TYPE"))
    h.set("CONTENT-TYPE", "text/plain")
    assert(h.len() == 1usize)
    assert(h.get("Content-Type") is .some(v2) && v2 == "text/plain")
    h.append("X-Custom", "a")
    h.remove("content-type")
    assert(h.len() == 1usize)
    assert(!h.contains("Content-Type"))

    // URL parsing
    u1 := match http.Url.parse("http://127.0.0.1:8080/users/42?active=true") {
        .ok(u) => u,
        .err(_) => panic("parse u1 failed"),
    }
    assert(u1.scheme.view() == "http")
    assert(u1.host.view() == "127.0.0.1")
    assert(u1.port == 8080u16)
    assert(u1.path.view() == "/users/42")
    assert(u1.query is .some(q) && q.view() == "active=true")
    assert(u1.requestTarget().view() == "/users/42?active=true")
    assert(u1.hostHeader().view() == "127.0.0.1:8080")

    u2 := match http.Url.parse("http://localhost") {
        .ok(u) => u,
        .err(_) => panic("parse u2 failed"),
    }
    assert(u2.port == 80u16)
    assert(u2.path.view() == "/")
    assert(u2.hostHeader().view() == "localhost")

    u3 := match http.Url.parse("http://[::1]:9000/v1") {
        .ok(u) => u,
        .err(_) => panic("parse u3 failed"),
    }
    assert(u3.host.view() == "::1")
    assert(u3.port == 9000u16)
    assert(u3.path.view() == "/v1")

    assert(http.Url.parse("ftp://example.com/a") is .err(.unsupportedScheme))
    assert(http.Url.parse("not-a-url") is .err(.invalidUrl))

    // Request path/query zero-alloc slicing & wire serialization
    req := http.Request.postText("/echo?k=1", "abc")
    assert(req.path() == "/echo")
    assert(req.query() is .some(rq) && rq == "k=1")
    wire := Vec(u8).new()
    http.serializeRequest(inout wire, req, "127.0.0.1:8080")
    assert(wire.len() > 20usize)
}
"#,
    );
}

#[test]
fn http_async_server_client_keepalive_and_chunked_work() {
    run_dark(
        r#"
use std.core.assert.assert
use std.http.{ StatusCode }
use std.string.String
async :: use std.async
http :: use std.http
net :: use std.net

router :: fn(req: in http.Request) -> http.Response {
    p := req.path()
    if req.method == .get && p == "/hello" {
        res := http.Response.ok("hello dark")
        res.header("X-Powered-By", "dark")
        return res
    }
    if req.method == .post && p == "/echo" {
        return http.Response.bytes(req.body.asSlice(), "text/plain")
    }
    if req.method == .get && p == "/json" {
        return http.Response.json("{\"ok\":true}")
    }
    return http.Response.notFound("nope")
}

main :: fn() {
    // 1. Concurrent zero-color async HTTP/1.1 server + Client (GET, POST, Keep-Alive reuse, 404)
    server := match http.Server.bind(http.SocketAddr.v4(http.Ipv4Addr.localhost(), 0u16)) {
        .ok(s) => s,
        .err(_) => panic("http bind failed"),
    }
    addr := match server.localAddr() {
        .ok(a) => a,
        .err(_) => panic("localAddr failed"),
    }
    baseUrl := String.fromStr("http://127.0.0.1:")
    baseUrl.pushStr(addr.port.toString().view())

    helloUrl := baseUrl.clone()
    helloUrl.pushStr("/hello?from=test")
    echoUrl := baseUrl.clone()
    echoUrl.pushStr("/echo")
    jsonUrl := baseUrl.clone()
    jsonUrl.pushStr("/json")
    missingUrl := baseUrl.clone()
    missingUrl.pushStr("/missing")

    ok := async.run {
        pair := async.all(
            {
                // Serve 3 concurrent connections (one-shot GET, one-shot POST, and 3-req Keep-Alive Client)
                match server.serveN(3usize, router) {
                    .ok(_) => true,
                    .err(_) => false,
                }
            },
            {
                // Connection 1: one-shot http.get
                r1 := match http.get(helloUrl.view()) {
                    .ok(r) => r,
                    .err(_) => panic("get /hello failed"),
                }
                assert(r1.status == StatusCode.ok())
                assert(r1.headers.get("x-powered-by") is .some(v) && v == "dark")
                t1 := match r1.text() {
                    .ok(s) => s,
                    .err(_) => panic("t1 utf8"),
                }
                assert(t1.view() == "hello dark")

                // Connection 2: one-shot http.post
                r2 := match http.post(echoUrl.view(), "payload-123".asBytes(), "text/plain") {
                    .ok(r) => r,
                    .err(_) => panic("post /echo failed"),
                }
                assert(r2.status == StatusCode.ok())
                t2 := match r2.text() {
                    .ok(s) => s,
                    .err(_) => panic("t2 utf8"),
                }
                assert(t2.view() == "payload-123")

                // Connection 3: reusable http.Client sending 3 requests over ONE keep-alive socket!
                client := http.Client.new()
                k1 := match client.get(jsonUrl.view()) {
                    .ok(r) => r,
                    .err(_) => panic("keepalive 1 failed"),
                }
                assert(k1.status == StatusCode.ok())
                assert(k1.headers.get("content-type") is .some(ct) && ct == "application/json")
                tk1 := match k1.text() { .ok(s) => s, .err(_) => panic("tk1") }
                assert(tk1.view() == "{\"ok\":true}")

                k2 := match client.post(echoUrl.view(), "reuse-conn".asBytes(), "text/plain") {
                    .ok(r) => r,
                    .err(_) => panic("keepalive 2 failed"),
                }
                tk2 := match k2.text() { .ok(s) => s, .err(_) => panic("tk2") }
                assert(tk2.view() == "reuse-conn")

                k3 := match client.get(missingUrl.view()) {
                    .ok(r) => r,
                    .err(_) => panic("keepalive 3 failed"),
                }
                assert(k3.status == StatusCode.notFound())
                client.close()
                true
            },
        )
        pair.0 && pair.1
    }
    assert(ok)

    // 2. Transfer-Encoding: chunked decoding over async TCP!
    rawListener := match net.TcpListener.bind(http.SocketAddr.v4(http.Ipv4Addr.localhost(), 0u16)) {
        .ok(l) => l,
        .err(_) => panic("raw bind failed"),
    }
    rawAddr := match rawListener.localAddr() {
        .ok(a) => a,
        .err(_) => panic("raw localAddr failed"),
    }
    chunkUrl := String.fromStr("http://127.0.0.1:")
    chunkUrl.pushStr(rawAddr.port.toString().view())
    chunkUrl.pushStr("/chunked")

    chunkOk := async.run {
        pair := async.all(
            {
                acc := match rawListener.accept() {
                    .ok(a) => a,
                    .err(_) => panic("raw accept failed"),
                }
                buf: [256]u8 = _
                _ = acc.stream.read(out buf)
                rawResp := "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"
                _ = acc.stream.writeAll(rawResp.asBytes())
                true
            },
            {
                r := match http.get(chunkUrl.view()) {
                    .ok(v) => v,
                    .err(_) => panic("chunked get failed"),
                }
                assert(r.status == StatusCode.ok())
                t := match r.text() { .ok(s) => s, .err(_) => panic("chunk utf8") }
                t.view() == "hello world"
            },
        )
        pair.0 && pair.1
    }
    assert(chunkOk)
}
"#,
    );
}
