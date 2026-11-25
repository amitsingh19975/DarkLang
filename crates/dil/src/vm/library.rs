//! Dynamic libraries: opened by the VM itself (`dlopen`), so an external function is patched to the address `dlsym` gives.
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
//! A parameter or a result may be a struct **by value**, `struct<c, ...>` or `tuple<c, ...>` (C's layout: the language's own is not, and the declaration is refused with
//! that said), whose fields are integers up to 64 bits, `f32`, `f64`, pointers, structs and arrays of them (a union has none by value):
//!
//! ```text
//! func.func private @div(i32, i32) -> struct<c, quot: i32, rem: i32> attributes {lib = "c", cc = "c"}
//! func.func private @ldiv(i64, i64) -> struct<c, quot: i64, rem: i64> attributes {lib = "c", cc = "c"}
//! ```
//!
//! libffi passes it as the target's C ABI does (in registers, in two, or in memory, a large result through a pointer the caller makes). Only the VM does
//! this: native code does not make such a call (LLVM does not follow the C ABI for an aggregate, and a remainder came back wrong), so the JIT refuses the
//! program (`E191`) and the VM runs it. A struct by value is not in a boxed entry, a callback or an exported function.

use std::ffi::{CStr, CString, c_void};
use std::sync::Arc;

use dark_lang_adt::map::ConcurrentMap;

/// An open library. Never closed while the VM lives: the addresses patched into entry cells point into it.
pub struct Library {
    handle: *mut c_void,
}

// SAFETY: a `dlopen` handle is a process-wide token; `dlsym` on it is thread safe.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

fn last_error() -> String {
    // SAFETY: `dlerror` returns null or a NUL-terminated message owned by libc
    unsafe {
        let e = libc::dlerror();
        if e.is_null() {
            "unknown error".into()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    }
}

/// The file names to try for a library name, most likely first.
fn candidates(name: &str) -> Vec<String> {
    if name.contains('/') || name.contains('.') {
        return vec![name.to_owned()];
    }
    let bare = name.strip_prefix("lib").unwrap_or(name);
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
    out.push(format!("lib{bare}.{extension}"));
    out.extend(
        versioned
            .iter()
            .map(|v| format!("lib{bare}.{extension}{v}")),
    );
    out
}

impl Library {
    pub fn open(name: &str) -> Result<Library, String> {
        if name == "process" {
            // SAFETY: a null path asks for the running program
            let handle = unsafe { libc::dlopen(std::ptr::null(), libc::RTLD_NOW) };
            return if handle.is_null() {
                Err(last_error())
            } else {
                Ok(Library { handle })
            };
        }
        let mut why = String::new();
        for file in candidates(name) {
            let path =
                CString::new(file.as_str()).map_err(|_| "a library name with a NUL".to_owned())?;
            // SAFETY: a valid C string; the handle is kept for the life of the VM
            let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(Library { handle });
            }
            why = last_error();
        }
        Err(format!("cannot open library `{name}`: {why}"))
    }

    pub fn symbol(&self, name: &str) -> Result<usize, String> {
        let c = CString::new(name).map_err(|_| "a symbol with a NUL".to_owned())?;
        // SAFETY: a valid handle and C string
        let address = unsafe { libc::dlsym(self.handle, c.as_ptr()) };
        if address.is_null() {
            Err(format!("no symbol `{name}`: {}", last_error()))
        } else {
            Ok(address as usize)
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
    lib.ends_with(".a") || lib.ends_with(".o") || lib.ends_with(".obj") || lib.ends_with(".lib")
}
