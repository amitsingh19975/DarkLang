use std::ops::Range;

use dark_lang_common::{lexer::token_buffer::TokenIndex, value_store::{IdentifierId, StringLiteralId}};

use crate::parser::{TokenizedBuffer, op::DialectRegistry};

use super::{
    attr::IrAttrValue,
    block::IrStructDef,
    dialect::IrDialectDecl,
    func::IrFunction,
    ids::{AttrId, TypeId},
    operand::IrOperand,
};

#[derive(Debug)]
pub struct IrGlobal {
    pub name: IdentifierId,
    pub ty: TypeId,
    pub initializer: Option<IrOperand>,
    pub attrs: AttrId,
    pub is_extern: bool,
}

#[derive(Debug, Clone)]
pub enum IrAliasValue {
    /// !Vec3 = !array<!f32, 3>
    Type(TypeId),

    /// @Main = @main
    Global(IdentifierId),

    /// #Message = "Hello"
    StrLit(StringLiteralId),

    /// #attr = { cpu = "x86" }
    AttrValue(IrAttrValue),

    /// A dialect-defined value whose structure the native IR does not interpret.
    ///
    /// During parsing the owning dialect converts whatever syntax it consumes
    /// into an entry in one of its own pools and writes the resulting index
    /// (or a packed pair of indices) into `payload`. The native IR stores and
    /// forwards this value without inspecting it.
    ///
    /// `kind` identifies which dialect and sub-concept owns the payload so the
    /// semantic pass knows which pool to look up:
    ///
    /// ```text
    /// alias MyMap  = affine.map<(d0)[s0] -> (d0 * s0)>
    ///   → kind    = "affine.map"
    ///   → payload = AffineMapPool index
    ///
    /// alias Sched  = omp_schedule(static, 4)
    ///   → kind    = "omp.schedule"
    ///   → payload = OmpSchedulePool index
    ///
    /// alias Combo  = my_dialect(typeA, attrB)
    ///   → kind    = "my_dialect.combo"
    ///   → payload = pack(TypeId, AttrId)   // two i32s packed into one u64
    /// ```
    Dialect {
        kind: StringLiteralId,
        dialect: &'static str,
        first_token: i32,
        last_token: i32,
        payload: u64,
        resolved: bool,
    },
}

impl IrAliasValue {
    pub fn resolve_dialect(&mut self, p: u64) {
        if let Self::Dialect {
            payload, resolved, ..
        } = self
        {
            *payload = p;
            *resolved = true;
        }
    }
}

#[derive(Debug)]
pub struct IrAlias {
    pub name: IdentifierId,
    pub value: IrAliasValue,
    /// Source token of the alias name (first identifier token after the sigil).
    /// `TokenIndex::INVALID` for synthetic aliases.
    pub name_token: TokenIndex,
}

/// A named, attributed sub-module block: `module @name #{ attrs } { items }`.
///
/// Items (functions, structs, globals) are stored contiguously in the parent
/// `IrModule`'s flat vectors.  The ranges record which slice belongs here,
/// enabling the dumper to reconstruct the original grouping and the backend to
/// apply inherited attributes without re-scanning every item.
#[derive(Debug)]
pub struct IrSubModule {
    /// Optional `@name` after the `module` keyword.
    pub name: IdentifierId,
    /// Inherited attr dict (e.g. `{ linkage = "external" }`).
    pub attrs: AttrId,
    /// Slice into `IrModule::functions`.
    pub func_range: Range<usize>,
    /// Slice into `IrModule::structs`.
    pub struct_range: Range<usize>,
    /// Slice into `IrModule::globals`.
    pub global_range: Range<usize>,
    /// First source token of the `module` keyword.
    pub src_token: TokenIndex,
    /// Source token of the `@name` sigil (the `@` token).
    /// `TokenIndex::INVALID` for anonymous sub-modules.
    pub name_token: TokenIndex,
}

#[derive(Debug)]
pub struct IrModule {
    pub buf: TokenizedBuffer,
    pub dialects: DialectRegistry,

    pub functions: Vec<IrFunction>,
    pub structs: Vec<IrStructDef>,
    pub globals: Vec<IrGlobal>,
    pub aliases: Vec<IrAlias>,

    /// Dialect-defined module-level declarations.
    /// Populated for module items that belong to a registered dialect
    /// but are not functions, structs, globals, or aliases.
    pub dialect_decls: Vec<IrDialectDecl>,

    /// Named/attributed sub-module blocks (`module @name #{ } { }`).
    /// Each records index ranges into the flat `functions`/`structs`/`globals`
    /// vecs so the dumper can reconstruct grouping and the backend can query
    /// which items inherit a sub-module's attrs.
    pub sub_modules: Vec<IrSubModule>,

    /// First source token of the root CST node (token 0 for top-level modules).
    /// Used as a fallback anchor for module-level diagnostics.
    pub src_token: TokenIndex,
}

impl IrModule {
    pub fn new(buf: TokenizedBuffer, reg: DialectRegistry) -> Self {
        Self {
            buf,
            dialects: reg,
            functions: Vec::new(),
            structs: Vec::new(),
            globals: Vec::new(),
            aliases: Vec::new(),
            dialect_decls: Vec::new(),
            sub_modules: Vec::new(),
            src_token: TokenIndex::INVALID,
        }
    }

    pub fn intern_ident(&self, name: &str) -> IdentifierId {
        self.buf
            .value_store
            .write()
            .expect("write lock")
            .identifiers()
            .intern(name)
    }

    pub fn intern_string(&self, s: &str) -> StringLiteralId {
        self.buf
            .value_store
            .write()
            .expect("write lock")
            .string_literals()
            .intern(s)
    }

    pub fn get_ident(&self, id: IdentifierId) -> &'static str {
        self.buf
            .value_store
            .write()
            .expect("read lock")
            .identifiers_ref()
            .get(id)
    }

    pub fn get_string(&self, id: StringLiteralId) -> &'static str {
        self.buf
            .value_store
            .write()
            .expect("read lock")
            .string_literals_ref()
            .get(id)
    }
}
