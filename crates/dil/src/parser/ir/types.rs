use dark_lang_common::value_store::IdentifierId;

use super::ids::TypeId;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrType {
    Unit,
    Bool,
    SignedInt(u32),
    UnsignedInt(u32),
    Float(FloatKind),

    Ptr(TypeId),
    Array(TypeId, ArrayDim),
    Vec(TypeId, u32),
    Memref(TypeId, Vec<MemrefDim>),
    FuncType {
        inputs: Vec<TypeId>,
        outputs: Vec<TypeId>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatKind {
    F16,     // half
    BF16,    // bfloat
    F32,     // float
    F64,     // double
    F80,     // x86_fp80
    F128,    // fp128
    PpcF128, // ppc_fp128
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArrayDim {
    Fixed(u64), // !array<!i32, 128>
    Dynamic,    // !array<!i32, ?>
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemrefDim {
    Fixed(u64),
    Dynamic,
    Symbol(IdentifierId),
}
