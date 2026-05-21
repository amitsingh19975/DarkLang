use dark_lang_common::value_store::{IdentifierId, IntId, RealId, StringLiteralId};

use crate::parser::{TokenizedBuffer, op::DialectRegistry};

use super::{
    block::IrStructDef,
    dialect::IrDialectDecl,
    func::IrFunction,
    ids::{AttrId, MetaId, TypeId},
    operand::IrOperand,
};

#[derive(Debug)]
pub struct IrGlobal {
    pub name: IdentifierId,
    pub ty: TypeId,
    pub initializer: Option<IrOperand>,
    pub attrs: AttrId,
    pub meta: MetaId,
    pub is_extern: bool,
}

#[derive(Debug, Clone)]
pub enum IrAliasValue {
    /// alias Vec3 = !array<!f32, 3>
    Type(TypeId),

    /// alias MaxSize = 1024
    Int(IntId),

    /// alias Pi = 3.14159
    Real(RealId),

    /// alias Main = @main
    Global(IdentifierId),

    /// alias Message = "Hello"
    StrLit(StringLiteralId),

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
    /// alias MyMap  = affine_map<(d0)[s0] -> (d0 * s0)>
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
