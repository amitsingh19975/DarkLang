# `std.db` — SQLite3 Database, Tag-Based ORM, Shared Preferences & Change Events

`std.db` brings embedded SQLite3, `std.cli`-style struct decorators (`#[db.col]`, `#[db.ignore]`), automatic additive schema migrations, crash-safe Shared Preferences (`Prefs`), and transaction-aware reactive change notifications to Dark.

## Platform Backends (Zero 9MB Vendored C Bloat)

| Target | Backend |
| :--- | :--- |
| **macOS / iOS / Linux / Android / BSD** | System `libsqlite3` (`<sqlite3.h>`, `lib = "sqlite3"`) |
| **Windows (10/11)** | Built-in `winsqlite3` (`<winsqlite/winsqlite3.h>`, `lib = "winsqlite3"` in `System32`) |
| **WASM / Web** | `@extern("dark_web_sq_*", lib = "env")` host bridge (browser SQLite WASM + OPFS / IndexedDB) |

---

## 1. Defining Models & Running CRUD (`std.db.orm`)

Plain Dark structs become SQLite tables with zero macro code-gen — just attach `#[db.col(...)]` or `#[db.ignore]` where needed:

```dark
db :: use std.db
use std.string.{ String }
use std.uuid.{ Uuid }

Note :: struct {
    #[db.col(pk = true)]
    id: Uuid,

    #[db.col(index = true)]
    title: String,

    body: String,
    pinned: bool = false,
    label: ?String = .none,

    #[db.ignore]
    dirty: bool = false,
}

conn := db.Database.open("notes.db")?
db.migrate(&conn, Note)? // CREATE TABLE + auto ALTER TABLE ADD COLUMN + CREATE INDEX

id := Uuid.v7()
_ = db.insert(&conn, Note.{ id = id, title = String.from("Specs"), body = String.from("...") })?
found := db.findById(conn, Note, id)?
pinned := db.whereEq(conn, Note, "pinned", true)?
_ = db.upsert(&conn, Note.{ id = id, title = String.from("Specs v2"), body = String.from("..."), pinned = true })?
_ = db.deleteById(&conn, Note, id)?
```

### Supported `SqlField` Types (Extensible)
Built-in implementations of `SqlField`: `bool`, `i32`, `i64`, `u32`, `u64`, `f32`, `f64`, `String`, `Vec(u8)` (`BLOB`), `Uuid` (`TEXT`, chronological B-tree ordering for `Uuid.v7()`), and `Option(T)` (nullable). Implement `SqlField` for any custom type.

---

## 2. Transaction-Aware Database Change Events (`DbEvent`)

Register global or per-table listeners to keep UI views, caches, and sync workers automatically updated:

```dark
sub := conn.onTableChange("note", fn(in ev: db.DbEvent) {
    // ev.table, ev.op (.insert | .upsert | .delete | .migrate | .exec), ev.rowId
})

// Mutations inside a transaction are buffered and ONLY emitted after commit() succeeds
// (and discarded automatically on rollback()).
conn.begin()?
_ = db.insert(&conn, note)?
conn.commit()?

conn.unsubscribe(sub)
```

---

## 3. Typed Shared Preferences & Change Events (`std.db.prefs`)

`Prefs` stores typed struct settings and ad-hoc keys inside an atomic, crash-safe SQLite `_dark_prefs` table:

```dark
AppSettings :: struct {
    darkMode: bool = true,
    fontScale: f32 = 1.0,
    workspace: String,
    #[db.ignore]
    sessionOnly: bool = false,
}

p := db.Prefs.open("prefs.db")?
sub := p.onChange(fn(in ev: db.PrefsEvent) {
    // ev.key, ev.op (.set | .remove | .save)
})

s := p.load(AppSettings)?
s.darkMode = false
p.save(s)?

// Ad-hoc keys:
p.set("launch_count", 42i64)?
n := p.get("launch_count", 0i64)
p.unsubscribe(sub)
```

---

## 4. Reactive `std.ui` Integration (`usePrefsValue`, `usePrefsModel`, `useDbWatch`)

Bind preferences and database tables directly to `std.ui` views:

```dark
use std.ui.{ toggle, useDbWatch, usePrefsValue }

// Two-way persistent preference binding (like SwiftUI @AppStorage):
darkMode := usePrefsValue(&prefs, "dark_mode", true, key = "pref-dm")
toggle("Dark Mode", darkMode)

// Recompose automatically whenever the `note` table changes:
_ := useDbWatch(&conn, tableName = "note", key = "watch-notes")
```

---

## 5. Encrypted Shared Preferences & OS `SecureStore` (Keychain / CredMan / Keystore / Vault)

| Target | `SecureStore` Backend |
| :--- | :--- |
| **macOS / iOS** | Apple Keychain Services (`Security.framework`, `kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`) |
| **Windows** | Windows Credential Manager (`advapi32.dll`: `CredWriteW` / `CredReadW` / `CredDeleteW`, OS DPAPI encrypted) |
| **Linux / BSD** | User-private (`0700`/`0600`) ChaCha20-Poly1305 AEAD vault under `$XDG_DATA_HOME/dark_secure/` keyed via HKDF-SHA256 from `/etc/machine-id` + `getuid()` |
| **Android** | `@extern("dark_android_keystore_*", lib = "env")` JNI host bridge (Android Keystore / StrongBox) |
| **WASM / Web** | `@extern("dark_web_secure_*", lib = "env")` JS host bridge (WebCrypto `SubtleCrypto` + IndexedDB) |

Combine `SecureStore` with `Prefs.openEncrypted` (**ChaCha20-Poly1305 AEAD** with fresh 12-byte nonces and key-bound AAD):

```dark
db :: use std.db

vault := db.SecureStore.new("com.myapp")
masterKey := vault.getOrCreateKey("prefs_master_key")?

prefs := db.Prefs.openEncrypted("app_prefs.db", masterKey)?
prefs.setSecretString("auth_token", "eyJhbGciOi...")?
token := prefs.getSecretString("auth_token")?
```

Or derive an encryption key from a user passphrase via PBKDF2-HMAC-SHA256:
```dark
prefs := db.Prefs.openWithPassphrase("vault.db", "my-passphrase", saltBytes)?
```
