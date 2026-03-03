use ahash::AHashMap;
use dark_lang_common::{define_index, index::Index, string_ext::StringExt, value_store::StringId};
use libloading::{Library, Symbol};

use crate::{module::Module, types::TypeDescriptor};

define_index!(ExternId {});

/// A parsed extern symbol reference.
///
/// Format in source / bytecode string table:
///   "libm:sin"          — load libm, look up sin
///   "libc.so.6:printf"  — explicit .so name
///   "sin"               — search the process image (RTLD_DEFAULT / NULL hmod)
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub(crate) struct ExternSymbol {
    pub(crate) raw: StringId,
    pub(crate) lib: StringId, // StringId::INVALID for no path
    pub(crate) name: StringId,
    pub(crate) args: Box<[TypeDescriptor]>,
    pub(crate) ret: TypeDescriptor,
}

impl ExternSymbol {
    /// name must be null-terminated
    fn new(
        raw: StringId,
        lib: StringId,
        name: StringId,
        args: Vec<TypeDescriptor>,
        ret: TypeDescriptor,
    ) -> Self {
        Self {
            raw,
            lib,
            name,
            args: args.into_boxed_slice(),
            ret,
        }
    }

    pub(crate) fn from_path(
        path: &str,
        module: &mut Module,
        args: Vec<TypeDescriptor>,
        ret: TypeDescriptor,
    ) -> Self {
        debug_assert!(!path.is_blank());
        let raw = module.strings.add(path.trim());

        if let Some((path, name)) = path.split_once(":") {
            debug_assert!(!name.is_blank());
            let path = module.strings.add(path.trim());
            let mut name = name.trim().to_string();
            name.push('\0');
            let name = module.strings.add(name);
            Self::new(raw, path, name, args, ret)
        } else {
            Self::new(raw, StringId::INVALID, raw, args, ret)
        }
    }
}

#[derive(Default)]
pub(crate) struct LibraryCache {
    handles: AHashMap<StringId, Library>,
    fns: AHashMap<ExternId, unsafe extern "C" fn()>,
}

impl LibraryCache {
    fn open(&mut self, lib: Option<&str>, lib_id: StringId) -> Result<&Library, String> {
        if !self.handles.contains_key(&lib_id) {
            let library = match lib {
                Some(name) => unsafe { Library::new(name) }
                    .map_err(|e| format!("failed to open {:?}: {e}", name))?,
                #[cfg(unix)]
                None => libloading::os::unix::Library::this().into(),
                #[cfg(windows)]
                None => libloading::os::windows::Library::this()
                    .map_err(|e| format!("failed to open process image: {e}"))?
                    .into(),
                #[cfg(not(any(unix, windows)))]
                None => return Err("dynamic linking not supported on this platform".into()),
            };
            self.handles.insert(lib_id, library);
        }
        Ok(self.handles.get(&lib_id).unwrap())
    }

    pub fn resolve(
        &mut self,
        extern_id: &ExternId,
        module: &Module,
    ) -> Result<unsafe extern "C" fn(), String> {
        // FIX 1: check cache before shadowing the id.
        if let Some(ptr) = self.fns.get(extern_id).copied() {
            return Ok(ptr);
        }

        let key = *extern_id;
        let sym = module.externs.get(extern_id);

        let lib_name = if sym.lib.is_valid() {
            Some(module.strings.get(&sym.lib))
        } else {
            None
        };

        let lib: &Library = self.open(lib_name, sym.lib)?;

        let func_name = module.strings.get(&sym.name);

        let ptr = unsafe {
            let symbol: Symbol<unsafe extern "C" fn()> = lib.get(func_name).map_err(|e| {
                format!(
                    "symbol {:?} not found: {e}",
                    &func_name[..func_name.len() - 1]
                )
            })?;
            std::mem::transmute(symbol.into_raw().into_raw())
        };

        self.fns.insert(key, ptr);
        Ok(ptr)
    }
}

impl Drop for LibraryCache {
    fn drop(&mut self) {
        // Must clear fn pointers before closing libraries — any pointer into
        // a library becomes invalid the moment that library is unloaded.
        self.fns.clear();

        let mut entries: Vec<(StringId, Library)> = self.handles.drain().collect();

        // FIX 4: sort by raw numeric id rather than via Ord on StringId.
        // INVALID (process image) sorts last so it is closed after named libs.
        entries.sort_unstable_by_key(|(id, _)| {
            if *id == StringId::INVALID {
                u32::MAX
            } else {
                id.as_unsigned()
            }
        });
        entries.reverse(); // highest index first = last-opened first

        for (lib_id, lib) in entries {
            if let Err(e) = lib.close() {
                eprintln!(
                    "[vm] warning: failed to close library {:?}: {e}",
                    if lib_id == StringId::INVALID {
                        "<process image>".to_string()
                    } else {
                        lib_id.as_unsigned().to_string()
                    }
                );
            }
        }
    }
}
