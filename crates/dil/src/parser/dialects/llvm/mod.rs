//! The `llvm` dialect, the part of MLIR's that our IR produces for the JIT: `llvm.inline_asm`, the aggregate ops (`mlir.undef`,
//! `insertvalue`, `extractvalue`), the memory ops (`load`, `store`, `getelementptr`, `alloca`, `ptrtoint`, `inttoptr`,
//! `mlir.zero`) and the types `!llvm.ptr` and `!llvm.struct<(…)>`.
//!
//! Nothing is parsed here: these ops and the type are made by passes (`asm-to-llvm`) and printed in MLIR's own syntax, so the
//! module can be handed to MLIR as text.
//!
//! ```text
//! %r = llvm.inline_asm has_side_effects asm_dialect = intel "add $0, $1", "=r,r" %a : (i64) -> i64
//! %x = llvm.extractvalue %s[0] : !llvm.struct<(i64, i64)>
//! ```

use dark_lang_adt::map::{AppendVec, ConcurrentMap};

pub mod build;
mod intrinsics;
mod lower;
mod syntax;
pub(crate) mod memory;
pub(crate) mod vm;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dialect::{
        dialect::{IrDialect, ParseContext},
        ids::DialectPayload,
        match_rule::MatchRule,
    },
    dumper::{DumpItem, Writer},
    ids::TypeId,
    module::Module,
    op::Op,
    types::Type,
};

crate::define_dialect_ops!(
    LlvmOp,
    crate::parser::ir::dialect::op_id::DialectKind::Llvm,
    "llvm",
    {
        LOAD => "load",
        STORE => "store",
        ALLOCA => "alloca",
        GEP => "getelementptr",
        PTRTOINT => "ptrtoint",
        INTTOPTR => "inttoptr",
        BITCAST => "bitcast",
        MLIR_UNDEF => "mlir.undef",
        MLIR_ZERO => "mlir.zero",
        MLIR_POISON => "mlir.poison",
        MLIR_GLOBAL => "mlir.global",
        MLIR_ADDRESSOF => "mlir.addressof",
        MLIR_CONSTANT => "mlir.constant",
        INSERTVALUE => "insertvalue",
        EXTRACTVALUE => "extractvalue",
        INLINE_ASM => "inline_asm",
        FUNC => "func",
        CALL => "call",
        RETURN => "return",
        UNREACHABLE => "unreachable",
        ATOMICRMW => "atomicrmw",
        CMPXCHG => "cmpxchg",
        FENCE => "fence",
        INTR_MEMCPY => "intr.memcpy",
        INTR_MEMMOVE => "intr.memmove",
        INTR_MEMSET => "intr.memset",
        INTR_ASSUME => "intr.assume",
        INTR_PREFETCH => "intr.prefetch",
        INTR_CTPOP => "intr.ctpop",
        INTR_CTLZ => "intr.ctlz",
        INTR_CTTZ => "intr.cttz",
        INTR_BSWAP => "intr.bswap",
        INTR_BITREVERSE => "intr.bitreverse",
        INTR_ABS => "intr.abs",
        INTR_FSHL => "intr.fshl",
        INTR_FSHR => "intr.fshr",
        INTR_UADD_SAT => "intr.uadd.sat",
        INTR_SADD_SAT => "intr.sadd.sat",
        INTR_USUB_SAT => "intr.usub.sat",
        INTR_SSUB_SAT => "intr.ssub.sat",
        INTR_UADD_WITH_OVERFLOW => "intr.uadd.with.overflow",
        INTR_SADD_WITH_OVERFLOW => "intr.sadd.with.overflow",
        INTR_USUB_WITH_OVERFLOW => "intr.usub.with.overflow",
        INTR_SSUB_WITH_OVERFLOW => "intr.ssub.with.overflow",
        INTR_UMUL_WITH_OVERFLOW => "intr.umul.with.overflow",
        INTR_SMUL_WITH_OVERFLOW => "intr.smul.with.overflow",
    }
);

#[derive(Debug, Default)]
pub struct LlvmDialect;

/// The field lists of the struct types made so far; the payload of a `!llvm.struct` is an index into it.
#[derive(Default)]
pub struct LlvmTypes {
    structs: AppendVec<Vec<TypeId>>,
    struct_ids: ConcurrentMap<Vec<TypeId>, usize>,
    arrays: AppendVec<(TypeId, u32)>,
    array_ids: ConcurrentMap<(TypeId, u32), usize>,
}

impl LlvmTypes {
    /// `!llvm.struct<(fields…)>`.
    pub fn struct_of(&self, ctx: &Context, module: &Module, fields: &[TypeId]) -> TypeId {
        let index = match self.struct_ids.get(fields) {
            Some(i) => *i,
            None => *self
                .struct_ids
                .entry(fields.to_vec())
                .or_insert_with(|| self.structs.push(fields.to_vec())),
        };
        let dialect = ctx
            .registry
            .read()
            .lookup("llvm.struct", ParseContext::OpBody);
        ctx.intern_type(Type::Dialect {
            kind: module.intern_string("llvm.struct"),
            dialect,
            payload: DialectPayload::from_u32s(index as u32, 0),
        })
    }

    /// `!llvm.array<len x elem>`.
    pub fn array_of(&self, ctx: &Context, module: &Module, elem: TypeId, len: u32) -> TypeId {
        let key = (elem, len);
        let index = match self.array_ids.get(&key) {
            Some(i) => *i,
            None => *self
                .array_ids
                .entry(key)
                .or_insert_with(|| self.arrays.push(key)),
        };
        let dialect = ctx
            .registry
            .read()
            .lookup("llvm.array", ParseContext::OpBody);
        ctx.intern_type(Type::Dialect {
            kind: module.intern_string("llvm.array"),
            dialect,
            payload: DialectPayload::from_u32s(index as u32, 0),
        })
    }

    /// The element type and length of the array type whose payload holds `index`.
    pub fn array(&self, index: usize) -> Option<(TypeId, u32)> {
        self.arrays.get(index).copied()
    }

    /// `!llvm.ptr`.
    pub fn ptr(ctx: &Context, module: &Module) -> TypeId {
        let dialect = ctx.registry.read().lookup("llvm.ptr", ParseContext::OpBody);
        ctx.intern_type(Type::Dialect {
            kind: module.intern_string("llvm.ptr"),
            dialect,
            payload: DialectPayload::INVALID,
        })
    }

    /// The fields of the struct type whose payload holds `index`.
    pub fn fields(&self, index: usize) -> Option<Vec<TypeId>> {
        self.structs.get(index).cloned()
    }
}

fn attr<'c>(ctx: &'c Context, module: &Module, op: &Op, key: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => ctx.get_attr(items.iter().find(|(k, _)| *k == key)?.1),
        _ => None,
    }
}

/// A string as MLIR spells it: `\"`, `\\`, and every other control character as two hex digits (`\0A`).
fn quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\{:02X}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn inline_asm(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
) -> Option<std::fmt::Result> {
    let string = |key: &str| match attr(ctx, module, op, key)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s)),
        _ => None,
    };
    let (text, constraints) = (string("asm_string")?, string("constraints")?);
    Some((|| {
        w.write_str("llvm.inline_asm")?;
        if attr(ctx, module, op, "has_side_effects").is_some() {
            w.write_str(" has_side_effects")?;
        }
        w.write_str(" ")?;
        w.write_str(&quoted(text))?;
        w.write_str(", ")?;
        w.write_str(&quoted(constraints))?;
        if !op.operands.is_empty() {
            w.write_str(" ")?;
            w.write_uses(module, &op.operands)?;
        }
        w.write_str(" : (")?;
        for (i, operand) in op.operands.iter().enumerate() {
            if i != 0 {
                w.write_str(", ")?;
            }
            w.write_type(ctx, module, module.value(operand.value).ty)?;
        }
        w.write_str(") -> ")?;
        match &op.results[..] {
            [] => w.write_str("()"),
            [(r, _)] => w.write_type(ctx, module, module.value(*r).ty),
            _ => w.write_str("<several results: pack them in a struct>"),
        }
    })())
}

/// The positions of an `extractvalue` or `insertvalue`: a dense array (as MLIR's), or one number.
fn positions(ctx: &Context, module: &Module, op: &Op) -> Option<Vec<i128>> {
    match attr(ctx, module, op, "position")? {
        AttrValue::Int(id, _) => Some(vec![module.get_int(*id)?]),
        AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) => values
            .iter()
            .map(|v| match v {
                AttrValue::Int(id, _) => module.get_int(*id),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn spell(positions: &[i128]) -> String {
    positions.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(", ")
}

fn extractvalue(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
) -> Option<std::fmt::Result> {
    let position = positions(ctx, module, op)?;
    let source = op.operands.first()?.value;
    Some((|| {
        w.write_str("llvm.extractvalue ")?;
        w.write_uses(module, &op.operands)?;
        write!(w, "[{}] : ", spell(&position))?;
        w.write_type(ctx, module, module.value(source).ty)
    })())
}

fn ty_of(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    v: crate::parser::ir::ids::ValueId,
) -> std::fmt::Result {
    w.write_type(ctx, module, module.value(v).ty)
}

/// The memory and aggregate ops, in MLIR's custom syntax.
fn memory(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
    name: &str,
) -> Option<std::fmt::Result> {
    let result = op.results.first().map(|(r, _)| *r);
    let operand = |i: usize| op.operands.get(i).map(|u| u.value);
    Some((|| match name {
        "llvm.mlir.undef" => {
            write!(w, "{name} : ")?;
            ty_of(w, ctx, module, result.ok_or(std::fmt::Error)?)
        }
        "llvm.insertvalue" => {
            let (container, value) = (
                operand(0).ok_or(std::fmt::Error)?,
                operand(1).ok_or(std::fmt::Error)?,
            );
            w.write_str("llvm.insertvalue ")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands[0..1])?;
            write!(
                w,
                "[{}] : ",
                spell(&positions(ctx, module, op).ok_or(std::fmt::Error)?)
            )?;
            let _ = value;
            ty_of(w, ctx, module, container)
        }
        _ => Err(std::fmt::Error),
    })())
}

/// `llvm.func [linkage] @name(%a: i32) -> i32 { … }` is written as a `func.func` is, and is one: the body is `llvm` ops, which are lowered like any others.
impl crate::parser::cst::dialect::IrCstParser for LlvmDialect {
    /// `!llvm.struct<(i32, f32)>` and `!llvm.array<4 x i32>`: the types inside, as the body of the type.
    fn parse(
        &self,
        p: &mut crate::parser::cst::parser::Parser,
        name: &str,
        ctx: crate::parser::ir::dialect::dialect::ParseContext,
    ) -> crate::parser::cst::dialect::CstParserResult {
        use crate::{
            lexer::Tok::*,
            parser::cst::{dialect::CstParserResult, node::NodeKind},
        };
        if ctx != crate::parser::ir::dialect::dialect::ParseContext::TypeInner || !p.at(LAngle) {
            return CstParserResult::Skip;
        }
        match name {
            "llvm.struct" => {
                let m = p.start();
                p.bump_any();
                // `packed` and a name of an identified struct are not kept
                while p.at(Identifier) || p.at(StringLiteral) {
                    p.bump_any();
                    p.eat(Comma);
                }
                if p.expect(LParen) {
                    p.delimited(RParen, Some(Comma), |p| {
                        p.ty();
                    });
                }
                p.expect(RAngle);
                m.complete(p, NodeKind::AttrDialect);
                CstParserResult::Success
            }
            "llvm.array" => {
                let m = p.start();
                p.bump_any();
                if p.at(IntLiteral) {
                    p.bump_any();
                }
                p.expect_kw("x");
                p.ty();
                p.expect(RAngle);
                m.complete(p, NodeKind::AttrDialect);
                CstParserResult::Success
            }
            _ => CstParserResult::Skip,
        }
    }

    fn parse_op(&self, p: &mut crate::parser::cst::parser::Parser, name: &str) -> crate::parser::cst::dialect::CstParserResult {
        use crate::lexer::Tok::{At, Identifier};
        if syntax::handles(name) {
            return syntax::parse(p, name);
        }
        if memory::handles(name) {
            return memory::parse(p, name);
        }
        if name == "llvm.unreachable" {
            p.opt_attr_dict();
            return crate::parser::cst::dialect::CstParserResult::Success;
        }
        if name != "llvm.func" {
            return crate::parser::cst::dialect::CstParserResult::Skip;
        }
        // the linkage (`internal`, `external`, …) is not kept
        if p.at(Identifier) && p.nth_at(1, At) {
            p.bump_any();
        }
        crate::parser::cst::dialect::IrCstParser::parse_op(&crate::parser::dialects::func::FuncDialect, p, "func.func")
    }
}

impl crate::parser::convert::dialect::IrConverter for LlvmDialect {
    fn convert_op(&self, cx: &mut crate::parser::convert::dialect::OpConv<'_, '_>, name: &str) -> crate::parser::convert::dialect::ConvertResult {
        if syntax::handles(name) {
            return syntax::convert(cx, name);
        }
        if memory::handles(name) {
            return memory::convert(cx, name);
        }
        if name == "llvm.unreachable" {
            if let Some(dict) = cx.find(crate::parser::cst::node::NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            return crate::parser::convert::dialect::ConvertResult::Success;
        }
        if name != "llvm.func" {
            return crate::parser::convert::dialect::ConvertResult::Skip;
        }
        let done = crate::parser::convert::dialect::IrConverter::convert_op(&crate::parser::dialects::func::FuncDialect, cx, "func.func");
        cx.rename("func.func");
        done
    }
}

impl IrDialect for LlvmDialect {
    fn as_cst_parser(&self) -> Option<&dyn crate::parser::cst::dialect::IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn op_dialect_id(&self) -> u16 {
        LlvmOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        LlvmOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        LlvmOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn name(&self) -> &'static str {
        "llvm"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("llvm.")]
    }

    /// Every op of MLIR's `llvm` dialect (the table is made from its documentation).
    fn valid_ops(&self) -> &'static [&'static str] {
        super::tables::LLVM_TABLE.valid_ops()
    }


    /// The ops that have a meaning in the VM are lowered to what the VM has (`lower`); the JIT takes all of them as they are.
    fn lowers_to(&self) -> &'static [&'static str] {
        &["arith"]
    }

    /// The ops with no lowering are what a backend takes.
    fn backend_ops(&self) -> &'static [&'static str] {
        static REST: std::sync::OnceLock<&'static [&'static str]> = std::sync::OnceLock::new();
        REST.get_or_init(|| {
            let lowered = lower::lowered();
            let rest: Vec<&'static str> = self.valid_ops().iter().copied().filter(|n| !lowered.contains(n)).collect();
            Box::leak(rest.into_boxed_slice())
        })
    }

    fn lowering_patterns(&self, to: &str, patterns: &mut crate::parser::rewrite::PatternSet) -> bool {
        if to != "arith" {
            return false;
        }
        lower::patterns(patterns);
        true
    }

    /// `!llvm.ptr` is the `ptr` type of the IR.
    fn builtin_types(&self) -> &'static [&'static str] {
        &["llvm.ptr", "llvm.struct", "llvm.array"]
    }

    fn builtin_type(
        &self,
        name: &str,
        params: &[TypeId],
        text: &str,
    ) -> Option<crate::parser::ir::dialect::dialect::Builtin> {
        use crate::parser::ir::dialect::dialect::Builtin;
        match name {
            "llvm.ptr" => Some(Builtin::New(Type::Ptr)),
            // a struct is its fields' types, in order: a field that was not a type is not a struct here
            "llvm.struct" => Some(Builtin::Tuple(params.to_vec())),
            "llvm.array" => {
                let len = text.strip_prefix('<')?.split('x').next()?.parse::<u64>().ok()?;
                Some(Builtin::Array(*params.first()?, len))
            }
            _ => None,
        }
    }

    /// `llvm.intr.assume %c`: a fact LLVM may use (it is undefined behaviour when it is false). The VM takes it as given and does nothing.
    /// `llvm.unreachable`: the end of a block that cannot be reached (after a call that does not return); the VM stops if it is.
    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        if memory::handles(frame.op_name())
            || matches!(
                frame.op_name(),
                "llvm.intr.memcpy" | "llvm.intr.debugtrap" | "llvm.inline_asm"
            )
        {
            return vm::exec(frame, op);
        }
        match frame.op_id() {
            LlvmOp::INTR_ASSUME | LlvmOp::INTR_PREFETCH => Ok(Some(crate::vm::Flow::Next)),
            LlvmOp::UNREACHABLE => Err("reached an unreachable".into()),
            _ => Ok(None),
        }
    }

    fn vm_define(
        &self,
        ctx: &Context,
        module: &Module,
        op: crate::parser::ir::ids::OpId,
        runtime: &dark_lang_common::runtime::Runtime,
    ) -> Result<(), String> {
        vm::define(ctx, module, op, runtime)
    }

    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
        Some(self)
    }

    fn vm_relocate(
        &self,
        ctx: &Context,
        module: &Module,
        op: crate::parser::ir::ids::OpId,
        runtime: &dark_lang_common::runtime::Runtime,
        resolve: &mut dyn FnMut(&str) -> Result<usize, String>,
    ) -> Result<(), String> {
        vm::relocate(ctx, module, op, runtime, resolve)
    }

    fn mlir_convert(
        &self,
        ctx: &Context,
        module: &Module,
        op: crate::parser::ir::ids::OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        memory::mlir_convert(ctx, module, op, emit)
    }

    /// `ptr` is `!llvm.ptr`.
    fn mlir_type(
        &self,
        ctx: &Context,
        module: &Module,
        ty: TypeId,
        _convert: &dyn Fn(TypeId) -> TypeId,
    ) -> Option<TypeId> {
        matches!(ctx.get_type(ty.base()), Some(Type::Ptr)).then(|| LlvmTypes::ptr(ctx, module))
    }

    fn as_type_verifier(&self) -> Option<&dyn crate::parser::verify::TypeVerify> {
        Some(self)
    }

    fn op_flags(&self, name: &str) -> crate::parser::ir::flags::OpFlags {
        use crate::parser::ir::flags::OpFlags;
        if let Some(flags) = memory::flags(name) {
            return flags;
        }
        match name {
            "llvm.unreachable" => OpFlags::TERMINATOR | OpFlags::NORETURN,
            "llvm.intr.prefetch" => OpFlags::MAY_STORE,
            "llvm.intr.uadd.sat"
            | "llvm.intr.sadd.sat"
            | "llvm.intr.uadd.with.overflow"
            | "llvm.intr.sadd.with.overflow"
            | "llvm.intr.umul.with.overflow"
            | "llvm.intr.smul.with.overflow"
            | "llvm.intr.smax"
            | "llvm.intr.smin"
            | "llvm.intr.umax"
            | "llvm.intr.umin" => OpFlags::PURE | OpFlags::COMMUTATIVE,
            "llvm.intr.usub.sat"
            | "llvm.intr.ssub.sat"
            | "llvm.intr.ushl.sat"
            | "llvm.intr.sshl.sat"
            | "llvm.intr.usub.with.overflow"
            | "llvm.intr.ssub.with.overflow"
            | "llvm.intr.abs"
            | "llvm.intr.bitreverse"
            | "llvm.intr.bswap"
            | "llvm.intr.ctpop"
            | "llvm.intr.ctlz"
            | "llvm.intr.cttz"
            | "llvm.intr.fshl"
            | "llvm.intr.fshr"
            | "llvm.intr.stepvector"
            | "llvm.intr.vscale"
            | "llvm.bitcast"
            | "llvm.freeze" => OpFlags::PURE,
            _ => super::tables::LLVM_TABLE.op_flags(name),
        }
    }

    /// Maps DIL's canonical memory/atomic/alignment attributes to the exact names and types MLIR's
    /// `llvm` dialect expects (`volatile` -> `volatile_`, `readonly` -> `invariant` on `llvm.load`,
    /// `nontemporal`/`inbounds` as unit attrs, `alignment` as `i64`, `ordering` names as `i64`).
    fn mlir_op_attrs(
        &self,
        ctx: &Context,
        module: &Module,
        op: crate::parser::ir::ids::OpId,
        attrs: &mut crate::parser::ir::mlir::MlirAttrs,
    ) -> Result<(), String> {
        normalize_op_attrs(ctx, module, op, attrs)
    }

    fn init_store(&self, ctx: &Context) {
        let _ = ctx.extension::<LlvmTypes>();
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        self.valid_ops()
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    /// The ops written in the custom syntax of `syntax.rs`: the editor offers their form, and the types are checked against it.
    fn op_spec(&self, name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        syntax::find(name)
    }

    fn dump(
        &self,
        w: &mut Writer<'_>,
        ctx: &Context,
        module: &Module,
        item: DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        match item {
            DumpItem::Operation(op) => match module.get_string(op.name) {
                "llvm.inline_asm" => inline_asm(w, ctx, module, op),
                "llvm.extractvalue" => extractvalue(w, ctx, module, op),
                name @ "llvm.insertvalue" => memory(w, ctx, module, op, name),
                name if self::syntax::handles(name) => self::syntax::dump(w, ctx, module, op),
                name if self::memory::handles(name) => self::memory::dump(w, ctx, module, op),
                _ => None,
            },
            DumpItem::Type {
                kind: "llvm.ptr", ..
            } => Some(w.write_str("!llvm.ptr")),
            DumpItem::Type {
                kind: "llvm.struct",
                payload,
            } => {
                let fields = ctx
                    .extension::<LlvmTypes>()
                    .fields(payload.to_u32s().0 as usize)?;
                Some((|| {
                    w.write_str("!llvm.struct<(")?;
                    for (i, f) in fields.iter().enumerate() {
                        if i != 0 {
                            w.write_str(", ")?;
                        }
                        w.write_type(ctx, module, *f)?;
                    }
                    w.write_str(")>")
                })())
            }
            _ => None,
        }
    }
}

impl crate::parser::verify::TypeVerify for LlvmDialect {
    fn checks_op(&self, name: &str) -> bool {
        memory::ACCESSES.contains(&name)
    }

    fn type_findings(
        &self,
        env: &crate::parser::verify::TypeEnv<'_>,
        op: crate::parser::ir::ids::OpId,
        out: &mut Vec<crate::parser::verify::Finding>,
    ) {
        memory::alignment(env, op, out);
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod memory_tests;
#[cfg(test)]
mod syntax_tests;

impl crate::parser::verify::DialectVerify for LlvmDialect {
    fn verify(&self, cx: &crate::parser::verify::VerifyCx<'_>, ops: &[crate::parser::ir::ids::OpId]) {
        // the arity of every op of the table, then what is the dialect's own
        if let Some(table) = super::tables::LLVM_TABLE.as_verifier() {
            table.verify(cx, ops);
        }
        let module = cx.module();
        for &op in ops {
            if module.get_string(module.op(op).name) != "llvm.mlir.global" {
                continue;
            }
            if let Err(why) = memory::relocations(cx.ctx(), module, op) {
                let name = module.get_ident(module.op(op).sym_name);
                cx.error(op, format!("the relocations of the global `@{name}` are wrong: {why}"));
            }
        }
    }
}

impl crate::parser::ir::dialect::lsp::DialectLsp for LlvmDialect {
    fn hover_op(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let custom = match op_name {
            "llvm.inline_asm" => Some("MLIR LLVM inline assembly op (`asm_string`, `constraints`)."),
            "llvm.mlir.global" => Some("Defines a module-level global variable or constant symbol (`@name`)."),
            "llvm.mlir.addressof" => Some("Produces a `!llvm.ptr` pointing to a global or function symbol `@name`."),
            "llvm.getelementptr" => Some("Computes an element address offset from a `!llvm.ptr` base without dereferencing memory."),
            "llvm.load" => Some("Loads a value from an `!llvm.ptr` address."),
            "llvm.store" => Some("Stores a value to an `!llvm.ptr` address."),
            "llvm.alloca" => Some("Allocates stack memory on the current function frame, returning `!llvm.ptr`."),
            "llvm.extractvalue" => Some("Extracts a field/element from an `!llvm.struct` or `!llvm.array` by constant index."),
            "llvm.insertvalue" => Some("Returns a copy of an `!llvm.struct` or `!llvm.array` with one element replaced."),
            "llvm.mlir.undef" => Some("Materializes an undefined LLVM SSA value."),
            "llvm.mlir.zero" => Some("Materializes a zero-initialized LLVM SSA value."),
            "llvm.unreachable" => Some("Marks an unreachable execution path (terminator)."),
            _ => None,
        };
        let described = intrinsics::describe(op_name);
        let custom = custom.map(str::to_owned).or(described);
        let table = super::tables::LLVM_TABLE.hover_op(lsp, op, op_name);
        // where the op runs: the ones the VM lowers, and the ones that only the JIT has
        let status = op_name.starts_with("llvm.intr.").then(|| intrinsics::vm_status(lower::lowered().contains(&op_name)));
        let parts: Vec<String> = [custom, table, status.map(str::to_owned)].into_iter().flatten().collect();
        (!parts.is_empty()).then(|| parts.join("\n\n"))
    }

    fn hover_type(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        type_name: &str,
    ) -> Option<String> {
        let doc = match type_name {
            "ptr" => "Opaque LLVM pointer type (`!llvm.ptr`).",
            "struct" => "LLVM aggregate structure type (`!llvm.struct<(field_types...)>`).",
            "array" => "LLVM fixed-size array type (`!llvm.array<N x elem>`).",
            _ => return None,
        };
        Some(doc.to_owned())
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{
            LspCompletionKind, push_matching_items, push_matching_snippets,
        };
        if let Some(brace) = line_prefix.rfind('{') {
            let before = line_prefix[..line_prefix.len() - token.len()].trim_end();
            if !line_prefix[brace + 1..].contains('}') && !before.ends_with('=') {
                if line_prefix.contains("llvm.load") || line_prefix.contains("llvm.store") {
                    push_matching_snippets(
                        &[
                            ("alignment", "alignment = ${1:8} : i64", "access alignment in bytes (i64)"),
                            (
                                "ordering",
                                "ordering = \"${1|monotonic,acquire,release,acq_rel,seq_cst,unordered,not_atomic|}\"",
                                "LLVM atomic memory ordering",
                            ),
                            ("syncscope", "syncscope = \"${1:singlethread}\"", "atomic synchronization scope"),
                        ],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                    push_matching_items(
                        &[
                            ("volatile", "volatile access (maps to MLIR llvm `volatile_`)"),
                            ("nontemporal", "non-temporal cache hint (UnitAttr)"),
                            ("readonly", "invariant load hint (maps to MLIR llvm `invariant`)"),
                        ],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                    return;
                } else if line_prefix.contains("llvm.getelementptr") {
                    push_matching_items(
                        &[("inbounds", "pointer arithmetic stays within allocated object")],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                    return;
                } else if line_prefix.contains("llvm.alloca") {
                    push_matching_snippets(
                        &[("alignment", "alignment = ${1:8} : i64", "stack slot alignment in bytes (i64)")],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                    return;
                } else if line_prefix.contains("llvm.mlir.global") {
                    push_matching_snippets(
                        &[
                            ("alignment", "alignment = ${1:8} : i64", "global symbol alignment in bytes (i64)"),
                            ("relocs", "relocs = [{offset = ${1:0} : i64, symbol = @${2:sym}}]", "symbol relocation entries"),
                        ],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                    push_matching_items(
                        &[
                            ("constant", "immutable global constant"),
                            ("dso_local", "symbol resolves within same linkage unit"),
                        ],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                    return;
                }
            }
        }
        if line_prefix.contains("llvm.mlir.global") {
            push_matching_items(
                &[
                    ("constant", "immutable global constant"),
                    ("internal", "internal linkage"),
                    ("external", "external linkage"),
                    ("private", "private linkage"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        } else if line_prefix.contains("llvm.inline_asm") {
            push_matching_items(
                &[
                    ("has_side_effects", "assembly has observable side effects"),
                    ("asm_dialect = intel", "use Intel assembly syntax"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        }
    }

    fn signature_help(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        super::tables::LLVM_TABLE.signature_help(lsp, offset, line_prefix)
    }
}

/// Normalizes DIL `llvm` op attributes into the names and types MLIR's `llvm` dialect expects.
/// Shared between [`LlvmDialect::mlir_op_attrs`] (ops that cross as-is) and [`memory::mlir_convert`]
/// (ops rewritten to legalize `index` operands/results).
pub(super) fn normalize_op_attrs(
    ctx: &Context,
    module: &Module,
    op: crate::parser::ir::ids::OpId,
    attrs: &mut crate::parser::ir::mlir::MlirAttrs,
) -> Result<(), String> {
    use crate::parser::ir::mlir::MlirAttr;

    let op_name = module.get_string(module.op(op).name);
    let i64t = ctx.intern_type(Type::Integer(64));

    for hint in ["overflowFlags", "fastmathFlags"] {
        let _ = attrs.take(hint);
    }
    if let Some(v) = attrs.take("volatile") {
        if v.as_flag_bool().unwrap_or(true) {
            attrs.set("volatile_", MlirAttr::Unit);
        }
    }
    if let Some(v) = attrs.take("nontemporal") {
        if v.as_flag_bool().unwrap_or(true) {
            attrs.set("nontemporal", MlirAttr::Unit);
        }
    }
    if op_name == "llvm.load" {
        if let Some(v) = attrs.take("readonly") {
            if v.as_flag_bool().unwrap_or(true) {
                attrs.set("invariant", MlirAttr::Unit);
            }
        }
    }
    if op_name == "llvm.getelementptr" {
        let mut flags = 0i64;
        // LLVM 22 `GEPNoWrapFlags`: inboundsFlag = 1, nusw = 2, nuw = 4, inbounds = 3 (inboundsFlag | nusw).
        if let Some(v) = attrs.take("inbounds") {
            if v.as_flag_bool().unwrap_or(true) {
                flags |= 3;
            }
        }
        if let Some(v) = attrs.take("nusw") {
            if v.as_flag_bool().unwrap_or(true) {
                flags |= 2;
            }
        }
        if let Some(v) = attrs.take("nuw") {
            if v.as_flag_bool().unwrap_or(true) {
                flags |= 4;
            }
        }
        if flags != 0 {
            let i32t = ctx.intern_type(Type::Integer(32));
            attrs.set("noWrapFlags", MlirAttr::Int(flags, Some(i32t)));
        }
    }
    if let Some(a) = attrs.get("alignment").filter(|_| !op_name.starts_with("llvm.intr.")) {
        if let Some(n) = a.as_int(ctx, module) {
            attrs.set("alignment", MlirAttr::Int(n, Some(i64t)));
        }
    }
    for key in ["ordering", "success_ordering", "failure_ordering"] {
        if let Some(word) = attrs.get(key).and_then(|v| v.as_str(module)) {
            let code = memory::ORDERINGS
                .iter()
                .find(|&&(name, _)| name == word)
                .map(|&(_, n)| n)
                .ok_or_else(|| format!("`{word}` is not a valid LLVM atomic ordering"))?;
            attrs.set(key, MlirAttr::Int(code, Some(i64t)));
        }
    }
    if op_name == "llvm.intr.assume" {
        attrs.set("operandSegmentSizes", MlirAttr::DenseI32(vec![1, 0]));
        attrs.set("op_bundle_sizes", MlirAttr::DenseI32(vec![]));
    }
    Ok(())
}
