//! Dynamic libraries: opened cross-platform by the VM via [`libloading`], so an external function is patched to the address its symbol resolves to.
//!
//! ```text
//! func.func private @strlen(!llvm.ptr) -> i64 attributes {lib = "c", cc = "c"}
//! func.func private @cos(f64) -> f64 attributes {lib = "m", cc = "c", symbol = "cos"}
//! func.func private @snprintf(!llvm.ptr, i64, !llvm.ptr) -> i32 attributes {lib = "c", cc = "c", variadic}
//! ```
//!
//! `lib` is a library name (`"c"`, `"libm"`), a file name or a path; `"process"` is the running program itself. `symbol` is the name in the
//! library when it differs from the function's.
//!
//! A parameter or a result may be a struct **by value**, `struct<...>` or `tuple<...>` (C's layout: the language's own is not, and the declaration is refused with
//! that said), whose fields are integers up to 64 bits, `f32`, `f64`, pointers, structs and arrays of them (a union has none by value):
//!
//! ```text
//! func.func private @div(i32, i32) -> struct<quot: i32, rem: i32> attributes {lib = "c", cc = "c"}
//! func.func private @ldiv(i64, i64) -> struct<quot: i64, rem: i64> attributes {lib = "c", cc = "c"}
//! ```
//!
//! libffi passes it as the target's C ABI does (in registers, in two, or in memory, a large result through a pointer the caller makes). Only the VM does
//! this: native code does not make such a call (LLVM does not follow the C ABI for an aggregate, and a remainder came back wrong), so the JIT refuses the
//! program (`E191`) and the VM runs it. A struct by value is not in a boxed entry, a callback or an exported function.

use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use dark_lang_adt::map::ConcurrentMap;

/// An open dynamic library. Kept alive in [`Libraries`] for as long as the VM lives so addresses
/// patched into entry cells remain valid.
pub struct Library {
    inner: libloading::Library,
}

/// The file names to try for a library name, most likely first.
fn candidates(name: &str) -> Vec<String> {
    if let Some(fw) = name.strip_prefix("framework:") {
        return vec![
            format!("/System/Library/Frameworks/{fw}.framework/{fw}"),
            format!("/Library/Frameworks/{fw}.framework/{fw}"),
        ];
    }
    if name.contains('/') || name.contains('\\') || name.contains('.') {
        return vec![name.to_owned()];
    }
    let bare = name.strip_prefix("lib").unwrap_or(name);
    if cfg!(target_os = "windows") {
        let mut out = Vec::new();
        if bare == "c" || bare == "m" {
            out.push("ucrtbase.dll".to_owned());
            out.push("msvcrt.dll".to_owned());
        }
        out.push(format!("{bare}.dll"));
        out.push(format!("lib{bare}.dll"));
        return out;
    }
    let (extension, versioned): (&str, &[&str]) = if cfg!(target_os = "macos") {
        ("dylib", &[])
    } else {
        ("so", &[".6", ".1", ".2"])
    };
    let mut out = Vec::new();
    if bare == "c" {
        out.push(if cfg!(target_os = "macos") {
            "libSystem.B.dylib".to_owned()
        } else {
            "libc.so.6".to_owned()
        });
    }
    if bare == "m" && cfg!(target_os = "macos") {
        out.push("libSystem.B.dylib".to_owned());
    }
    if bare == "objc" && cfg!(target_os = "macos") {
        out.push("/usr/lib/libobjc.A.dylib".to_owned());
    }
    out.push(format!("lib{bare}.{extension}"));
    out.extend(
        versioned
            .iter()
            .map(|v| format!("lib{bare}.{extension}{v}")),
    );
    out
}

/// Opens the running executable itself (`"process"`).
fn open_process() -> Result<libloading::Library, String> {
    #[cfg(unix)]
    {
        Ok(libloading::Library::from(libloading::os::unix::Library::this()))
    }
    #[cfg(windows)]
    {
        libloading::os::windows::Library::this()
            .map(libloading::Library::from)
            .map_err(|e| e.to_string())
    }
}

impl Library {
    pub fn open(name: &str) -> Result<Library, String> {
        if name.contains('\0') {
            return Err("a library name with a NUL".to_owned());
        }
        if name == "process" {
            return Ok(Library { inner: open_process()? });
        }
        let mut why = String::new();
        for file in candidates(name) {
            // SAFETY: loading a dynamic library may execute its init routines; kept open for the life of the VM.
            match unsafe { libloading::Library::new(&file) } {
                Ok(inner) => return Ok(Library { inner }),
                Err(e) => why = e.to_string(),
            }
        }
        Err(format!("cannot open library `{name}`: {why}"))
    }

    pub fn symbol(&self, name: &str) -> Result<usize, String> {
        if name.contains('\0') {
            return Err("a symbol with a NUL".to_owned());
        }
        // SAFETY: `self.inner` stays alive in `Libraries` for the lifetime of the VM.
        let sym: libloading::Symbol<'_, *mut c_void> = unsafe { self.inner.get(name.as_bytes()) }
            .map_err(|e| format!("no symbol `{name}`: {e}"))?;
        let ptr = unsafe { sym.try_as_raw_ptr() }
            .ok_or_else(|| format!("no symbol `{name}`: null address"))?;
        if ptr.is_null() {
            Err(format!("no symbol `{name}`: null address"))
        } else {
            Ok(ptr as usize)
        }
    }
}

/// The libraries a VM has opened, by the name that asked for them.
#[derive(Default)]
pub struct Libraries {
    open: ConcurrentMap<String, Arc<Library>>,
}

impl Libraries {
    pub fn get(&self, name: &str) -> Result<Arc<Library>, String> {
        if let Some(found) = self.open.get(name) {
            return Ok(found.clone());
        }
        let opened = Arc::new(Library::open(name)?);
        Ok(self.open.entry(name.to_owned()).or_insert(opened).clone())
    }
}

/// Opens what `dlopen` cannot: a static archive (`.a`) or an object file (`.o`) is not loadable code until something links it. The VM does
/// not link; a loader that can is given to it ([`Vm::set_object_loader`](super::Vm::set_object_loader)): `dark-lang-mlir` has one over ORC's
/// JIT linker, which loads only the archive members a symbol needs, resolves their own undefined symbols against the process and the other
/// loaded code, and gives the address.
pub trait ObjectLoader: Send + Sync {
    /// The address of `symbol` in the archive or object file at `path`.
    fn load(&self, path: &str, symbol: &str) -> Result<usize, String>;

    /// Tells the loader's JIT that `name` is at `address` (a function the VM found with `dlsym`, under the name the IR uses), so code the JIT
    /// compiles that calls `name` reaches the same function: this is how a dylib other than the process, and a `symbol = "..."` rename, are
    /// visible to native code. Defining a name twice is not an error.
    fn define(&self, _name: &str, _address: usize) -> Result<(), String> {
        Ok(())
    }
}

/// Whether a `lib` names a file for an [`ObjectLoader`], not for `dlopen`.
pub fn is_object(lib: &str) -> bool {
    lib.ends_with(".a")
        || lib.ends_with(".o")
        || lib.ends_with(".obj")
        || lib.ends_with(".lib")
        || lib.ends_with(".bc")
}

/// Bare-VM fallback for LLVM bitcode (`.bc`) libraries when no ORC [`ObjectLoader`] is attached:
/// compiles `<bc_path>` into a cached companion `.dylib`/`.so` once on demand so lightweight VMs
/// without `dark-lang-mlir` can still execute bitcode-backed C/C++ helpers.
pub fn bitcode_fallback_dylib(bc_path: &str) -> Result<String, String> {
    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let dylib_path = format!("{bc_path}.{ext}");
    if Path::new(&dylib_path).exists() {
        return Ok(dylib_path);
    }
    let compiler = std::env::var("DARK_CLANGXX_BIN")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            for cand in ["/opt/homebrew/opt/llvm/bin/clang++", "/usr/bin/clang++"] {
                if Path::new(cand).exists() {
                    return Some(cand.to_owned());
                }
            }
            None
        })
        .unwrap_or_else(|| "clang++".to_owned());

    let mut cmd = std::process::Command::new(&compiler);
    cmd.arg("-shared").arg("-O2").arg("-fPIC");
    if cfg!(target_os = "macos") {
        cmd.arg("-undefined").arg("dynamic_lookup");
        if let Ok(out) = std::process::Command::new("xcrun").arg("--show-sdk-path").output()
            && out.status.success()
        {
            let sdk = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if !sdk.is_empty() && Path::new(&sdk).exists() {
                cmd.arg("-isysroot").arg(sdk);
            }
        }
    }
    cmd.arg(bc_path);
    let sidecar = format!("{bc_path}.libs");
    if let Ok(contents) = std::fs::read_to_string(&sidecar) {
        for line in contents.lines().map(str::trim).filter(|l| !l.is_empty()) {
            if let Some(fw) = line.strip_prefix("framework:") {
                cmd.arg("-framework").arg(fw);
                continue;
            }
            if line == "swiftCore" && cfg!(target_os = "macos") {
                cmd.arg("-L/usr/lib/swift").arg("-lswiftCore");
                continue;
            }
            let p = Path::new(line);
            if p.exists() {
                cmd.arg(p);
                if let Some(parent) = p.parent() {
                    cmd.arg(format!("-Wl,-rpath,{}", parent.display()));
                }
            } else if line != "c" && line != "c++" && line != "stdc++" {
                cmd.arg(format!("-l{line}"));
            }
        }
    }
    cmd.arg("-o").arg(&dylib_path);
    let output = cmd
        .output()
        .map_err(|e| format!("failed to run `{compiler}` to link bitcode `{bc_path}`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("`{compiler}` failed to link bitcode `{bc_path}`:\n{stderr}"));
    }
    Ok(dylib_path)
}
