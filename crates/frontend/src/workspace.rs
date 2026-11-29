//! A workspace (frontend-arch.md section 12.11): one build's packages, the libraries every file gets without importing
//! them, and its trusted syntax list. The driver or the build program chooses them (frontend-syntax.md sections 14, 15
//! and 23); the compiler has none built in.
//!
//! There are two libraries, and three ways to build (Rust's `std`, `no_std` and `no_core`):
//!
//! - [`Workspace::std`]: `core` and `std`. The default.
//! - [`Workspace::core`]: `core` only. No stdlib (no allocator, strings, printing, ...), but the language's minimum is
//!   there: its forms (`if`, `for`, `match`), its types and their operators.
//! - [`Workspace::bare`]: neither. No forms and no types but the IR's; a program brings its own (`use.syntax`, `use`),
//!   which is how a `core` is written.

use crate::ids::PackageId;

#[derive(Default)]
pub struct Workspace {
    pub packages: Vec<PackageId>,
    /// The language's minimum: its forms, its types and their operators. None in a bare build.
    pub core: Option<PackageId>,
    /// The standard library, built on `core`. None without a stdlib.
    pub std: Option<PackageId>,
    /// The trusted syntax list (section 23), in order: the forms their files export are active in every file with no
    /// import, and those files are parsed first. A trusted package sees only the ones listed before it (`std` sees
    /// `core`'s), so its own files import its own forms explicitly (`use.syntax .syntax`). Any other package's forms
    /// need `use.syntax`.
    pub trusted: Vec<PackageId>,
}

impl Workspace {
    /// `core` and `std`, both trusted, `core` first: every file gets both, and `std` gets `core`'s forms.
    pub fn std(core: PackageId, std: PackageId) -> Self {
        Workspace {
            core: Some(core),
            std: Some(std),
            trusted: vec![core, std],
            ..Workspace::default()
        }
    }

    /// No stdlib: `core` only, trusted.
    pub fn core(core: PackageId) -> Self {
        Workspace {
            core: Some(core),
            trusted: vec![core],
            ..Workspace::default()
        }
    }

    /// Neither library: nothing is in force without an import.
    pub fn bare() -> Self {
        Workspace::default()
    }
}
