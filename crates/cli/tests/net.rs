//! Real OS loopback TCP/UDP and cross-target tests for `std.net` under both VM (`--no-jit`) and JIT (`--jit-eager`).

use std::process::Command;

fn run_dark(name: &str, source: &str, mode: &str) -> String {
    let dir = std::env::temp_dir().join(format!("dark-{name}-{}-{mode}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, source).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    let mut command = Command::new(env!("CARGO_BIN_EXE_dark"));
    command.arg(&file).args(["--lib-dir", lib, "--run", "main", mode]);
    let out = command.output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(
        out.status.success(),
        "{mode} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

const NET_SRC: &str = r#"
use std.io.{ println }
net :: use std.net
thread :: use std.thread

main :: fn() -> i64 {
    // 1. Address parsing & predicates
    ip := match net.Ipv4Addr.parse("127.0.0.1") {
        .ok(a) => a,
        .err(_) => return 10,
    }
    assert(ip == net.Ipv4Addr.localhost())
    assert(ip.isLoopback())
    assert(!ip.isPrivate())
    assert(net.Ipv4Addr.fromBits(ip.toBits()) == ip)
    assert(net.Ipv4Addr.new(192u8, 168u8, 1u8, 1u8).isPrivate())
    assert(net.Ipv4Addr.parse("01.2.3.4") is .err(.invalidSyntax))
    assert(net.Ipv4Addr.parse("256.0.0.1") is .err(.outOfRange))

    sa := match net.SocketAddr.parse("127.0.0.1:8080") {
        .ok(a) => a,
        .err(_) => return 11,
    }
    assert(sa == net.SocketAddr.localhost(8080u16))
    assert(net.SocketAddr.parse("127.0.0.1:99999") is .err(.outOfRange))

    // 2. TCP loopback echo across threads
    listener := match net.TcpListener.bind(net.SocketAddr.localhost(0u16)) {
        .ok(l) => l,
        .err(_) => return 20,
    }
    boundAddr := match listener.localAddr() {
        .ok(a) => a,
        .err(_) => return 21,
    }
    assert(boundAddr.port > 0u16)

    thread.scope { |s|
        s.spawn {
            if listener.accept() is .ok(conn) {
                assert(conn.peer.ip.isLoopback())
                buf: [64]u8 = _
                if conn.stream.read(out buf) is .ok(got) {
                    _ = conn.stream.writeAll(got)
                }
            }
        }

        if net.TcpStream.connect(boundAddr) is .ok(client) {
            assert(client.setNodelay(true) is .ok(_))
            assert(client.writeAll("ping tcp".asBytes()) is .ok(_))
            assert(client.shutdown(.write) is .ok(_))
            rbuf: [64]u8 = _
            if client.read(out rbuf) is .ok(got) {
                assert(got == "ping tcp".asBytes())
            } else {
                assert(false)
            }
        } else {
            assert(false)
        }
    }

    // 3. UDP loopback sendTo / recvFrom + connected send / recv
    u1 := match net.UdpSocket.bind(net.SocketAddr.localhost(0u16)) {
        .ok(u) => u,
        .err(_) => return 30,
    }
    u2 := match net.UdpSocket.bind(net.SocketAddr.localhost(0u16)) {
        .ok(u) => u,
        .err(_) => return 31,
    }
    a1 := match u1.localAddr() {
        .ok(a) => a,
        .err(_) => return 32,
    }
    a2 := match u2.localAddr() {
        .ok(a) => a,
        .err(_) => return 33,
    }
    assert(u1.sendTo("hello udp".asBytes(), a2) is .ok(_))
    ubuf: [64]u8 = _
    if u2.recvFrom(out ubuf) is .ok(pkt) {
        assert(pkt.data == "hello udp".asBytes())
        assert(pkt.from == a1)
    } else {
        return 34
    }

    assert(u2.connect(a1) is .ok(_))
    assert(u2.send("pong udp".asBytes()) is .ok(_))
    ubuf2: [64]u8 = _
    if u1.recv(out ubuf2) is .ok(got) {
        assert(got == "pong udp".asBytes())
    } else {
        return 35
    }

    println("net_ok")
    return 0
}
"#;

#[test]
fn net_addresses_tcp_and_udp_work() {
    for mode in ["--no-jit", "--jit-eager"] {
        let out = run_dark("std-net", NET_SRC, mode);
        assert_eq!(out.lines().next(), Some("net_ok"), "unexpected output in {mode}: {out}");
    }
}

#[test]
fn net_addresses_cross_target_check_passes() {
    let check_src = r#"
net :: use std.net

main :: fn() -> i64 {
    _ = net.Ipv4Addr.parse("127.0.0.1")
    _ = net.SocketAddr.parse("127.0.0.1:8080")
    _ = net.Ipv6Addr.localhost().isLoopback()
    return 0
}
"#;
    let dir = std::env::temp_dir().join(format!("dark-net-cross-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("main.dk");
    std::fs::write(&file, check_src).unwrap();
    let lib = concat!(env!("CARGO_MANIFEST_DIR"), "/../frontend/src/stdlib");
    for triple in [
        "wasm32-unknown-wasi",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "aarch64-apple-darwin",
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_dark"))
            .arg(&file)
            .args(["--lib-dir", lib, "--check", "--target", triple])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "std.net --check failed for {triple}:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}
