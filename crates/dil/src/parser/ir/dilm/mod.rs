//! `.dilm`: a module on disk, to be imported by another (the way a Rust crate imports an `rlib`).
//!
//! A file holds the top-level symbols of one module, each as an *item* that can be read apart from the others, an index that says what the items are
//! and what they refer to, and the hash of the content of each. A program that imports the file reads only the items it reaches (see
//! [`Module::link_dilm`](super::module::Module::link_dilm)), so a library is as big in memory as what is used of it.
//!
//! ```text
//! "DILM"                      magic
//! u32 le                      format version (FORMAT_VERSION)
//! str  compiler, edition, target triple
//! u8                          what the items hold (Payload: our IR, or MLIR)
//! n × str                     the dialects the items use
//! n × item entry              name, op name, content hash, flags, source range, names of the items it refers to, where its bytes are
//! the bytes of the items      one after the other
//! u128 le                     digest of everything before it
//! ```
//!
//! Integers are LEB128 and a string is its length and its UTF-8. An item (see `encode`) is made of tables local to it (strings, types, attributes) and
//! records of its ops, regions, blocks and values, which name each other by number: nothing in it is an id of the module it was written from.
//!
//! A function that has a body is also written as its declaration (an *interface*), so a program that only checks its calls reads the signature and
//! not the body (see [`Bodies`]).
//!
//! An item may apply the `type.def` of another item: the type names it by symbol, and the loader reads that item first (`Item::needs`). Types that are
//! defined in terms of each other across items are refused.
//!
//! Three versions say what a file may be read by. The *format* (`FORMAT_VERSION`) is the layout of the file itself and must be the compiler's exactly. The
//! *edition* (`CURRENT_EDITION`, one per unit) must be one the compiler knows. Each dialect has its own version (`IrDialect::version`), recorded in the
//! header: a file of an older one is upgraded as it is read (see [`UpgraderRegistry`]), a file of a newer one is refused. The compiler string is
//! only for people.
//!
//! What is deliberately not here yet: an item that refers to a value outside itself is refused at write time.

mod bytes;
mod decode;
mod encode;
mod link;
mod upgrade;

use std::sync::Arc;

use ahash::AHashMap;
use dark_lang_common::index::Index;

use super::{
    context::Context,
    func::SuspendKind,
    ids::OpId,
    loc::Loc,
    module::Module,
    source::{SourceRegistry, TokenSource},
};
use bytes::{Reader, Writer};

pub use encode::canonical_bytes;
pub use link::{Bodies, GEN_ARTIFACT, LinkReport, Roots, import_module};
pub use upgrade::{CURRENT_EDITION, OpRecord, Upgrader, UpgraderRegistry};

/// The version of the layout of the file. A file of another version is not read.
pub const FORMAT_VERSION: u32 = 9;

const MAGIC: &[u8; 4] = b"DILM";

/// What the bytes of an item are. The index, the hashes, the references and the versions are the same for both: they are worked out from our IR when
/// the file is written, whatever the items hold.
///
/// * `Ir`: our IR (`encode`). What the VM runs, and what imports are linked from, so the choice for a build that is lowered for the speed of building and
///   for debugging.
/// * `Mlir`: the item lowered to MLIR, as MLIR's bytecode, for a build that is optimized. The container does not know the codec: the `mlir` crate gives
///   `write_with` the bytes of each item (it lowers it) and reads them back through [`DilmFile::item_bytes`] into the JIT. An item that has no MLIR form
///   (a generic function, which is specialized by the importer; a type definition) stays `Ir` in the same file. Linking an item of this kind into a
///   `Module` is refused: there is no IR in it to link.
///
/// The `payload` of a file says what it was written for (`Mlir`: wherever MLIR has a form); the `payload` of an item says what that item holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Payload {
    Ir,
    Mlir,
}

impl Payload {
    fn code(self) -> u8 {
        match self {
            Payload::Ir => 0,
            Payload::Mlir => 1,
        }
    }
}

/// Why a file could not be written, read or linked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DilmError {
    BadMagic,
    /// The file is of another layout.
    Version { found: u32, expected: u32 },
    Truncated,
    /// The digest at the end is not the one of the bytes.
    Digest,
    Corrupt(String),
    /// Something that is not written (or read) yet.
    Unsupported(String),
    /// The file uses a dialect this context does not have.
    UnknownDialect(String),
    /// A symbol of that name is already defined where the file goes.
    Duplicate(String),
    /// The items hold another kind of code than the call wants (linking needs `Payload::Ir`).
    WrongPayload { found: Payload },
    /// The file was written for an edition this compiler does not know.
    Edition { found: String },
    /// The file has a dialect of a version this compiler has not got yet.
    DialectNewer { dialect: String, file: u32, compiler: u32 },
    /// The file has a dialect of an older version and nothing says how to upgrade it from there.
    MissingUpgrader { dialect: String, from: u32 },
}

impl std::fmt::Display for DilmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DilmError::BadMagic => write!(f, "not a .dilm file"),
            DilmError::Version { found, expected } => write!(f, "the file has format version {found}; this compiler reads version {expected}"),
            DilmError::Truncated => write!(f, "the file ends too soon"),
            DilmError::Digest => write!(f, "the file is damaged (its digest does not match)"),
            DilmError::Corrupt(what) => write!(f, "the file is damaged: {what}"),
            DilmError::Unsupported(what) => write!(f, "cannot be written to a .dilm file yet: {what}"),
            DilmError::UnknownDialect(name) => write!(f, "the file uses the dialect `{name}`, which is not registered"),
            DilmError::Duplicate(name) => write!(f, "`{name}` is already defined"),
            DilmError::WrongPayload { found } => write!(f, "the items of the file hold {found:?} code, which this cannot use"),
            DilmError::Edition { found } => write!(f, "the file is of edition `{found}`; this compiler reads edition `{CURRENT_EDITION}`"),
            DilmError::DialectNewer { dialect, file, compiler } => {
                write!(f, "the file uses version {file} of the dialect `{dialect}`; this compiler has version {compiler}, so only a newer compiler can read it")
            }
            DilmError::MissingUpgrader { dialect, from } => {
                write!(f, "the file uses version {from} of the dialect `{dialect}`, which is older than this compiler's, and there is no upgrader from it")
            }
        }
    }
}

impl std::error::Error for DilmError {}

/// Where an item was written in the source it came from (1 based, the end exclusive).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceRange {
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub end_line: u32,
    pub end_col: u32,
}

/// One item of a file, as the index describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    /// The symbol it defines.
    pub name: String,
    /// The op that defines it (`func.func`).
    pub op: String,
    /// The hash of its content, without what is only for people (see `encode`).
    pub hash: u128,
    /// It has generic parameters: a program that calls it needs the body to make an instance.
    pub generic: bool,
    /// What the bytes of this item are.
    pub payload: Payload,
    pub source: Option<SourceRange>,
    /// The other items of the file it refers to.
    pub deps: Vec<String>,
    /// The function is marked `inline`: a program that calls it needs the body.
    pub inline: bool,
    /// The function is marked `noexit` or `pure`: promises not to terminate the host process (`exit`/`abort`).
    pub noexit: bool,
    /// Cached coroutine/suspension summary (`SuspendKind`), avoiding recomputation across imports.
    pub suspend: SuspendKind,
    /// The items whose definitions its types name (a `type.def` it applies): they are loaded before it. Also in `deps`.
    pub needs: Vec<String>,
    /// The declaration of the function (`func.func private @name(types) -> types` with the attributes of the checks), when the item is a function that
    /// has a body.
    pub interface: Option<Interface>,
    /// Where the bytes of the source map of the item are, when it has one (see [`DilmFile::source_map`]).
    source_map: Option<(usize, usize)>,
    artifacts: Vec<ArtifactEntry>,
    offset: usize,
    len: usize,
}

impl Item {
    /// The key an artifact of this item is stored under when it was built for `target` (a triple) and `cpu` (its features): what it was built for, and the
    /// content hash of the item, so an artifact of other code is not taken for this one's.
    pub fn artifact_key(&self, target: &str, cpu: &str) -> String {
        artifact_key(target, cpu, self.hash)
    }

    /// The kind and the key of each artifact the file holds for the item.
    pub fn artifacts(&self) -> impl Iterator<Item = (&str, &str)> {
        self.artifacts.iter().map(|a| (a.kind.as_str(), a.key.as_str()))
    }
}

/// What an artifact was built for: a target triple, the features of the cpu, and the content hash of the item. Two keys are the same artifact only if all
/// three are.
pub fn artifact_key(target: &str, cpu: &str, hash: u128) -> String {
    format!("{target};{cpu};{hash:032x}")
}

/// Bytes kept with an item that were made from it for something specific (native code for a cpu, say), so that a program that has the same need does not
/// make them again. The file does not look inside: `kind` says what they are and `key` what they were made for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Artifact {
    /// What the bytes are (`"object"`, ...): the reader that knows the kind asks for it.
    pub kind: String,
    /// What they were built for (see [`artifact_key`]). A reader whose key is another one ignores them.
    pub key: String,
    pub bytes: Vec<u8>,
}

/// The item an artifact is asked for, as `write_with_artifacts` knows it.
pub struct ArtifactItem<'a> {
    pub op: OpId,
    pub name: &'a str,
    pub hash: u128,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ArtifactEntry {
    kind: String,
    key: String,
    offset: usize,
    len: usize,
}

/// The declaration of a function item: its own bytes, and the items that its types refer to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Interface {
    /// The other items of the file the declaration refers to (the definitions of types it uses).
    pub deps: Vec<String>,
    /// The ones that must be loaded before it.
    pub needs: Vec<String>,
    offset: usize,
    len: usize,
}

/// A dialect a file uses, and the version it had when the file was written (`IrDialect::version`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialectUse {
    pub name: String,
    pub version: u32,
}

/// A `.dilm` file that was read: the index is decoded, the items are not.
#[derive(Debug)]
pub struct DilmFile {
    bytes: Arc<[u8]>,
    pub compiler: String,
    pub edition: String,
    pub target: String,
    pub payload: Payload,
    /// The dialects the items use, with the version of each that the file was written with.
    pub dialects: Vec<DialectUse>,
    items: Vec<Item>,
    by_name: AHashMap<String, usize>,
    bodies: usize,
}

/// What `write_with` knows of an item while it writes the index.
struct Entry {
    name: String,
    op: String,
    hash: u128,
    generic: bool,
    inline: bool,
    noexit: bool,
    suspend: SuspendKind,
    kind: Payload,
    source: Option<SourceRange>,
    deps: Vec<String>,
    /// The names its declaration refers to, where its bytes are.
    interface: Option<(Vec<String>, Vec<String>, usize, usize)>,
    needs: Vec<String>,
    /// Where the source map of the item is.
    source_map: Option<(usize, usize)>,
    artifacts: Vec<ArtifactEntry>,
    offset: usize,
    len: usize,
}

/// Writes the top-level symbols of `module` as a `.dilm` file of our IR.
pub fn write(ctx: &Context, module: &Module) -> Result<Vec<u8>, DilmError> {
    write_with(ctx, module, Payload::Ir, &mut |_| Ok(None))
}

/// [`write`] with the kind of the items chosen. For `Payload::Mlir` the bytes of each item come from `lowered`, called with the op that defines it (the
/// `mlir` crate lowers the function and writes MLIR's bytecode); `None` keeps the item as IR.
pub fn write_with(
    ctx: &Context,
    module: &Module,
    payload: Payload,
    lowered: &mut dyn FnMut(OpId) -> Result<Option<Vec<u8>>, DilmError>,
) -> Result<Vec<u8>, DilmError> {
    write_edition(ctx, module, payload, lowered, CURRENT_EDITION)
}

/// [`write_with`] for an edition other than the current one (for tests of what a compiler does with a file of an edition it does not know).
pub(crate) fn write_edition(
    ctx: &Context,
    module: &Module,
    payload: Payload,
    lowered: &mut dyn FnMut(OpId) -> Result<Option<Vec<u8>>, DilmError>,
    edition: &str,
) -> Result<Vec<u8>, DilmError> {
    write_full(ctx, module, payload, lowered, edition, &mut |_| Ok(Vec::new()))
}

/// [`write_with`] with artifacts: `artifacts` is called for each item and gives what to keep with it. The reader finds them with [`DilmFile::artifact`].
pub fn write_with_artifacts(
    ctx: &Context,
    module: &Module,
    payload: Payload,
    lowered: &mut dyn FnMut(OpId) -> Result<Option<Vec<u8>>, DilmError>,
    artifacts: &mut dyn FnMut(&ArtifactItem) -> Result<Vec<Artifact>, DilmError>,
) -> Result<Vec<u8>, DilmError> {
    write_full(ctx, module, payload, lowered, CURRENT_EDITION, artifacts)
}

fn write_full(
    ctx: &Context,
    module: &Module,
    payload: Payload,
    lowered: &mut dyn FnMut(OpId) -> Result<Option<Vec<u8>>, DilmError>,
    edition: &str,
    artifacts: &mut dyn FnMut(&ArtifactItem) -> Result<Vec<Artifact>, DilmError>,
) -> Result<Vec<u8>, DilmError> {
    let top = module.module_block();
    let ops: Vec<OpId> = module.block_ops(top).collect();
    let mut names = Vec::new();
    for &op in &ops {
        let data = module.op(op);
        if !data.sym_name.is_valid() {
            return Err(DilmError::Unsupported(format!("a top-level `{}` that defines no symbol", module.get_string(data.name))));
        }
        names.push(module.get_ident(data.sym_name).to_owned());
    }
    let mut dialects: Vec<DialectUse> = Vec::new();
    let mut entries = Vec::new();
    let mut bodies = Writer::default();
    for (&op, name) in ops.iter().zip(&names) {
        let data = encode::encode(ctx, module, op)?;
        let mut deps: Vec<String> = Vec::new();
        for path in &data.refs {
            if let Some(first) = path.first() {
                if names.contains(first) && !deps.contains(first) {
                    deps.push(first.clone());
                }
            }
        }
        for need in &data.needs {
            if !deps.contains(need) {
                deps.push(need.clone());
            }
        }
        for &inner in &encode::Shape::of(module, op).ops {
            if let Some(d) = module.resolve_dialect(ctx, module.op(inner).dialect) {
                if !dialects.iter().any(|n| n.name == d.name()) {
                    dialects.push(DialectUse { name: d.name().to_owned(), version: d.version() });
                }
            }
        }
        let generic = {
            let key = module.keys.generics;
            matches!(ctx.get_attr(module.op(op).attrs).as_deref(), Some(super::attr::AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key))
        };
        let (body, kind) = match payload {
            Payload::Ir => (data.body, Payload::Ir),
            Payload::Mlir => match lowered(op)? {
                Some(bytes) => (bytes, Payload::Mlir),
                None => (data.body, Payload::Ir),
            },
        };
        let offset = bodies.bytes.len();
        bodies.bytes.extend_from_slice(&body);
        let interface = data.interface.map(|i| {
            let mut deps: Vec<String> = Vec::new();
            for path in &i.refs {
                if let Some(first) = path.first() {
                    if names.contains(first) && !deps.contains(first) {
                        deps.push(first.clone());
                    }
                }
            }
            for need in &i.needs {
                if !deps.contains(need) {
                    deps.push(need.clone());
                }
            }
            let at = bodies.bytes.len();
            bodies.bytes.extend_from_slice(&i.bytes);
            (deps, i.needs, at, i.bytes.len())
        });
        let source_map = {
            let ranges = op_ranges(ctx, module, op);
            if ranges.is_empty() {
                None
            } else {
                let bytes = write_source_map(&ranges);
                let at = bodies.bytes.len();
                bodies.bytes.extend_from_slice(&bytes);
                Some((at, bytes.len()))
            }
        };
        let kept = {
            let mut kept = Vec::new();
            for a in artifacts(&ArtifactItem { op, name, hash: data.hash })? {
                let at = bodies.bytes.len();
                bodies.bytes.extend_from_slice(&a.bytes);
                kept.push(ArtifactEntry { kind: a.kind, key: a.key, offset: at, len: a.bytes.len() });
            }
            kept
        };
        entries.push(Entry {
            name: name.clone(),
            op: module.get_string(module.op(op).name).to_owned(),
            hash: data.hash,
            generic,
            inline: data.inline,
            noexit: data.noexit,
            suspend: data.suspend,
            kind,
            source: source_range(ctx, module, op),
            deps,
            interface,
            needs: data.needs,
            source_map,
            artifacts: kept,
            offset,
            len: body.len(),
        });
    }

    let mut out = Writer::default();
    out.bytes.extend_from_slice(MAGIC);
    out.u32_le(FORMAT_VERSION);
    out.str(&format!("dark-lang-dil {}", env!("CARGO_PKG_VERSION")));
    out.str(edition);
    out.str(&module.target.triple.llvm_string());
    out.u8(payload.code());
    out.len(dialects.len());
    for d in &dialects {
        out.str(&d.name);
        out.var(u64::from(d.version));
    }
    out.len(entries.len());
    for e in &entries {
        out.str(&e.name);
        out.str(&e.op);
        out.u128_le(e.hash);
        out.u8(
            u8::from(e.generic)
                | (u8::from(e.inline) << 1)
                | (u8::from(e.interface.is_some()) << 2)
                | (u8::from(e.source_map.is_some()) << 3)
                | (u8::from(e.noexit) << 4)
                | ((e.suspend.bits() & 0x3) << 5),
        );
        out.u8(e.kind.code());
        match &e.source {
            Some(s) => {
                out.u8(1);
                out.str(&s.file);
                out.var(u64::from(s.line));
                out.var(u64::from(s.col));
                out.var(u64::from(s.end_line));
                out.var(u64::from(s.end_col));
            }
            None => out.u8(0),
        }
        out.len(e.deps.len());
        for d in &e.deps {
            out.str(d);
        }
        out.len(e.needs.len());
        for d in &e.needs {
            out.str(d);
        }
        out.var(e.offset as u64);
        out.var(e.len as u64);
        if let Some((deps, needs, offset, len)) = &e.interface {
            out.len(deps.len());
            for d in deps {
                out.str(d);
            }
            out.len(needs.len());
            for d in needs {
                out.str(d);
            }
            out.var(*offset as u64);
            out.var(*len as u64);
        }
        if let Some((offset, len)) = e.source_map {
            out.var(offset as u64);
            out.var(len as u64);
        }
        out.len(e.artifacts.len());
        for a in &e.artifacts {
            out.str(&a.kind);
            out.str(&a.key);
            out.var(a.offset as u64);
            out.var(a.len as u64);
        }
    }
    out.append(&bodies);
    let digest = encode::hash128(&out.bytes);
    out.u128_le(digest);
    Ok(out.bytes)
}

/// Where the item of `op` was written: what the op's location says, else the tokens of its name.
fn source_range(ctx: &Context, module: &Module, op: OpId) -> Option<SourceRange> {
    op_range(ctx, module, op)
}

/// Where each op of the item of `root` was written, by its number in the item (the order of the walk), for the ops that say.
fn op_ranges(ctx: &Context, module: &Module, root: OpId) -> Vec<(u32, SourceRange)> {
    encode::Shape::of(module, root)
        .ops
        .iter()
        .enumerate()
        .filter_map(|(n, &op)| op_range(ctx, module, op).map(|r| (n as u32, r)))
        .collect()
}

fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

/// The source map of an item: the files its ops were written in, and for each op that has one its place, each relative to the one before it (the ops
/// are in the order of the walk, which is the order of the source for the most part).
fn write_source_map(ranges: &[(u32, SourceRange)]) -> Vec<u8> {
    let mut files: Vec<&str> = Vec::new();
    for (_, r) in ranges {
        if !files.contains(&r.file.as_str()) {
            files.push(&r.file);
        }
    }
    let mut w = Writer::default();
    w.len(files.len());
    for f in &files {
        w.str(f);
    }
    w.len(ranges.len());
    let (mut prev_op, mut prev_line) = (0u32, 0i64);
    for (n, r) in ranges {
        w.var(u64::from(n - prev_op));
        prev_op = *n;
        w.var(files.iter().position(|f| *f == r.file).expect("listed") as u64);
        w.var(zigzag(i64::from(r.line) - prev_line));
        prev_line = i64::from(r.line);
        w.var(u64::from(r.col));
        w.var(u64::from(r.end_line.saturating_sub(r.line)));
        w.var(u64::from(r.end_col));
    }
    w.bytes
}

fn read_source_map(bytes: &[u8]) -> Result<Vec<(u32, SourceRange)>, DilmError> {
    let mut r = Reader::new(bytes);
    let mut files = Vec::new();
    for _ in 0..r.count()? {
        files.push(r.str()?.to_owned());
    }
    let n = r.count()?;
    let mut out = Vec::with_capacity(n);
    let (mut op, mut line) = (0u32, 0i64);
    for _ in 0..n {
        op = op.checked_add(r.var()? as u32).ok_or_else(|| DilmError::Corrupt("a source map is out of order".into()))?;
        let file = files.get(r.index()?).ok_or_else(|| DilmError::Corrupt("a source map names a file that is not listed".into()))?.clone();
        line += unzigzag(r.var()?);
        let col = r.var()? as u32;
        let end_line = (line as u32).saturating_add(r.var()? as u32);
        let end_col = r.var()? as u32;
        out.push((op, SourceRange { file, line: line as u32, col, end_line, end_col }));
    }
    Ok(out)
}

fn op_range(ctx: &Context, module: &Module, op: OpId) -> Option<SourceRange> {
    let data = module.op(op);
    if data.loc.is_valid() {
        match module.location(data.loc) {
            Loc::FileRange { file, line, col, end_line, end_col } => {
                return Some(SourceRange { file: module.get_string(*file).to_owned(), line: *line, col: *col, end_line: *end_line, end_col: *end_col });
            }
            Loc::File { file, line, col } => {
                return Some(SourceRange { file: module.get_string(*file).to_owned(), line: *line, col: *col, end_line: *line, end_col: *col });
            }
            Loc::Source { source, first, last } => {
                let (file, line, col, end_line, end_col) = ctx.extension::<SourceRegistry>().get(*source)?.range(*first, *last)?;
                return Some(SourceRange { file, line, col, end_line, end_col });
            }
            _ => {}
        }
    }
    if !data.name_span.is_valid() {
        return None;
    }
    let span = module.spans.try_get(&data.name_span)?;
    if !span.is_valid() {
        return None;
    }
    let first = span.start_index().value().max(0) as u32;
    let last = (span.end_index().value().max(0) as u32).max(first);
    let (file, line, col, end_line, end_col) = TokenSource::range(&*module.buf, first, last)?;
    Some(SourceRange { file, line, col, end_line, end_col })
}

impl DilmFile {
    /// Reads the index of a file. Checks the magic, the layout version and the digest; reads no item.
    pub fn open(bytes: impl Into<Arc<[u8]>>) -> Result<DilmFile, DilmError> {
        let bytes: Arc<[u8]> = bytes.into();
        if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
            return Err(DilmError::BadMagic);
        }
        if bytes.len() < MAGIC.len() + 4 + 16 {
            return Err(DilmError::Truncated);
        }
        let (body, digest) = bytes.split_at(bytes.len() - 16);
        let mut r = Reader::new(&body[MAGIC.len()..]);
        let version = r.u32_le()?;
        if version != FORMAT_VERSION {
            return Err(DilmError::Version { found: version, expected: FORMAT_VERSION });
        }
        if encode::hash128(body) != u128::from_le_bytes(digest.try_into().expect("sixteen bytes")) {
            return Err(DilmError::Digest);
        }
        let compiler = r.str()?.to_owned();
        let edition = r.str()?.to_owned();
        if edition != CURRENT_EDITION {
            return Err(DilmError::Edition { found: edition });
        }
        let target = r.str()?.to_owned();
        let payload = match r.u8()? {
            0 => Payload::Ir,
            1 => Payload::Mlir,
            _ => return Err(DilmError::Corrupt("a kind of items that is not known".into())),
        };
        let mut dialects = Vec::new();
        for _ in 0..r.count()? {
            dialects.push(DialectUse { name: r.str()?.to_owned(), version: r.var()? as u32 });
        }
        let mut items = Vec::new();
        for _ in 0..r.count()? {
            let name = r.str()?.to_owned();
            let op = r.str()?.to_owned();
            let hash = r.u128_le()?;
            let flags = r.u8()?;
            let generic = flags & 1 != 0;
            let inline = flags & 2 != 0;
            let has_interface = flags & 4 != 0;
            let has_map = flags & 8 != 0;
            let noexit = flags & 16 != 0;
            let suspend = SuspendKind::from_bits(flags >> 5);
            let kind = match r.u8()? {
                0 => Payload::Ir,
                1 => Payload::Mlir,
                _ => return Err(DilmError::Corrupt("a kind of item that is not known".into())),
            };
            let source = if r.u8()? == 1 {
                Some(SourceRange {
                    file: r.str()?.to_owned(),
                    line: r.var()? as u32,
                    col: r.var()? as u32,
                    end_line: r.var()? as u32,
                    end_col: r.var()? as u32,
                })
            } else {
                None
            };
            let mut deps = Vec::new();
            for _ in 0..r.count()? {
                deps.push(r.str()?.to_owned());
            }
            let mut needs = Vec::new();
            for _ in 0..r.count()? {
                needs.push(r.str()?.to_owned());
            }
            let offset = r.index()?;
            let len = r.index()?;
            let interface = if has_interface {
                let mut deps = Vec::new();
                for _ in 0..r.count()? {
                    deps.push(r.str()?.to_owned());
                }
                let mut needs = Vec::new();
                for _ in 0..r.count()? {
                    needs.push(r.str()?.to_owned());
                }
                Some(Interface { deps, needs, offset: r.index()?, len: r.index()? })
            } else {
                None
            };
            let source_map = if has_map { Some((r.index()?, r.index()?)) } else { None };
            let mut artifacts = Vec::new();
            for _ in 0..r.count()? {
                artifacts.push(ArtifactEntry { kind: r.str()?.to_owned(), key: r.str()?.to_owned(), offset: r.index()?, len: r.index()? });
            }
            items.push(Item { name, op, hash, generic, payload: kind, source, deps, inline, noexit, suspend, needs, interface, source_map, artifacts, offset, len });
        }
        // the bytes of the items start where the index ends
        let bodies = MAGIC.len() + r.consumed();
        let total = body.len() - bodies;
        let outside = |offset: usize, len: usize| offset.checked_add(len).is_none_or(|end| end > total);
        if items.iter().any(|i| outside(i.offset, i.len) || i.interface.as_ref().is_some_and(|f| outside(f.offset, f.len)) || i.source_map.is_some_and(|(o, l)| outside(o, l)) || i.artifacts.iter().any(|a| outside(a.offset, a.len))) {
            return Err(DilmError::Corrupt("an item lies outside the file".into()));
        }
        let by_name = items.iter().enumerate().map(|(n, i)| (i.name.clone(), n)).collect();
        Ok(DilmFile { bytes, compiler, edition, target, payload, dialects, items, by_name, bodies })
    }

    pub fn items(&self) -> &[Item] {
        &self.items
    }

    pub fn item(&self, name: &str) -> Option<&Item> {
        self.by_name.get(name).map(|&n| &self.items[n])
    }

    /// The bytes of an item: our IR for a `Payload::Ir` file, what `write_with` was given for another.
    pub fn item_bytes(&self, item: &Item) -> &[u8] {
        let start = self.bodies + item.offset;
        &self.bytes[start..start + item.len]
    }

    /// The bytes of the declaration of an item (our IR, whatever the payload of the item is).
    pub fn interface_bytes(&self, interface: &Interface) -> &[u8] {
        let start = self.bodies + interface.offset;
        &self.bytes[start..start + interface.len]
    }

    /// The artifact of kind `kind` kept with `item` for `key` (see [`Item::artifact_key`]), if the file has one. An artifact built for another key (another
    /// target or cpu, or for code that was other than this item's) is not returned.
    pub fn artifact(&self, item: &Item, kind: &str, key: &str) -> Option<&[u8]> {
        let a = item.artifacts.iter().find(|a| a.kind == kind && a.key == key)?;
        let start = self.bodies + a.offset;
        Some(&self.bytes[start..start + a.len])
    }

    /// Where the ops of an item were written, by their number in the item (the root is 0), for the ones that say. Empty when the file has no source map for
    /// the item.
    pub fn source_map(&self, item: &Item) -> Result<Vec<(u32, SourceRange)>, DilmError> {
        match item.source_map {
            Some((offset, len)) => {
                let start = self.bodies + offset;
                read_source_map(&self.bytes[start..start + len])
            }
            None => Ok(Vec::new()),
        }
    }

    /// Checks that every dialect the file uses is registered in `ctx`.
    pub fn check_dialects(&self, ctx: &Context, module: &Module) -> Result<(), DilmError> {
        for used in &self.dialects {
            if module.loc_reg.id_of(&used.name).is_none() && ctx.registry.read().id_of(&used.name).is_none() {
                return Err(DilmError::UnknownDialect(used.name.clone()));
            }
        }
        Ok(())
    }
}

impl Module {
    /// The hash of the content of the symbol `op` defines (what `write` stores for it): the same for two ops that differ only in the names of their
    /// values, the labels of their blocks, the name of the symbol, the order of the keys of their attributes, and where they were written.
    pub fn item_hash(&self, ctx: &Context, op: OpId) -> Result<u128, DilmError> {
        Ok(encode::encode(ctx, self, op)?.hash)
    }
}
