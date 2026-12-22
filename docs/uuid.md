# `std.uuid` — RFC 9562 Universally Unique Identifiers

`std.uuid` provides compact 16-byte stack-allocated [`Uuid`](../crates/frontend/src/stdlib/std/uuid.dk) values implementing RFC 9562 (`v4`, `v7`, `v5`), parsing, formatting, `PartialEq`/`Eq`, `PartialOrd`, `Hash`, and `Display`.

## Quick Start

```dark
use std.uuid.{ NAMESPACE_DNS, Uuid }

// Time-ordered UUIDv7 (recommended for SQLite / B-tree primary keys)
id := Uuid.v7()

// Cryptographically random UUIDv4 (backed by std.rand.fillOsRandom)
token := Uuid.v4()

// Deterministic SHA-1 UUIDv5
nsId := Uuid.v5Str(NAMESPACE_DNS, "www.example.com")

// Parse hyphenated, simple (32-char), braced ({...}), or URN (urn:uuid:...)
parsed := Uuid.parse("550e8400-e29b-41d4-a716-446655440000")

// Format & Display
s := id.toString()        // "0194..." (36-char lowercase hyphenated)
u := id.toUpperString()   // uppercase hyphenated
k := id.toSimpleString()  // 32-char hex without hyphens
r := id.toUrnString()     // "urn:uuid:..."
msg := f"Created record {id}"
```

## API Summary

- **Generation**:
  - `Uuid.v4() -> Uuid` / `Uuid.v4FromRng(inout rng) -> Uuid`
  - `Uuid.v7() -> Uuid` / `Uuid.v7FromTimestamp(unixMs: u64) -> Uuid`
  - `Uuid.v5(namespace: Uuid, name: []u8) -> Uuid` / `Uuid.v5Str(namespace: Uuid, name: str) -> Uuid`
- **Constants**: `NIL`, `MAX`, `NAMESPACE_DNS`, `NAMESPACE_URL`, `NAMESPACE_OID`, `NAMESPACE_X500`.
- **Conversion & Inspection**:
  - `Uuid.fromBytes([16]u8)`, `Uuid.fromSlice([]u8)`, `Uuid.fromU128(u128)`, `toU128() -> u128`, `asBytes() -> [16]u8`
  - `version() -> u8`, `variant() -> UuidVariant`, `isNil() -> bool`, `isMax() -> bool`, `timestampMs() -> Option(u64)` (for UUIDv7)
- **Traits**: `PartialEq`, `Eq`, `PartialOrd` (lexicographical big-endian byte order, matching chronological order for UUIDv7), `Hash`, `Display`.
