//! `struct.unpack` and `layout.*`. (There are no tuple ops: `tuple<i32, f32>` is the struct whose
//! fields are named `0` and `1`, so `struct.extract %t, 1 : tuple<i32, f32>` reads the second.)
//!
//! ```text
//! %a, %b = struct.unpack %s : struct<a: i32, b: i32>     every field, in order
//! %n = layout.size_of : struct<a: i8, b: i32>           the layout of a type, in bytes, as an `index`
//! %m = layout.align_of : struct<a: i8, b: i32>
//! %o = layout.offset_of b : struct<a: i8, b: i32>       where a field starts
//! %l = layout.cache_line                                  the target's cache line, in bytes
//! %p = layout.cache_pad                                   how far apart threads keep their data (a line, or two)
//! %c = layout.cache_size {level = 1}                      the bytes of that level of the data cache (0 if there is none)
//! ```
//!
//! The `layout` ops fold to constants once the type is concrete (`simplify`): a generic parameter has
//! no layout until it is specialized.

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::{TypeMismatch, UnknownField};

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        dialects::shaped::op_uses,
        ir::{
            attr::AttrValue,
            context::Context,
            dumper::Writer,
            ids::TypeId,
            module::Module,
            op::Op,
            types::{Field, Type},
        },
    },
};

pub(super) fn is_extra(name: &str) -> bool {
    name.starts_with("layout.") || name == "struct.unpack"
}

/// A field name: a bare identifier, or the position of a field of a tuple, in a `Name` node.
fn name_node(p: &mut Parser) {
    let n = p.start();
    if !p.eat(IntLiteral) {
        p.expect(Identifier);
    }
    n.complete(p, NodeKind::Name);
}

pub(super) fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "struct.unpack" => {
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        "layout.size_of" | "layout.align_of" => {
            p.colon_type();
        }
        // layout.cache_line      layout.cache_pad
        "layout.cache_line" | "layout.cache_pad" | "layout.cache_size" => {
            p.opt_attr_dict();
        }
        "layout.offset_of" => {
            name_node(p);
            p.colon_type();
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

fn attrs(cx: &mut OpConv) {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    let index = cx.intern_type(Type::Index);
    match name {
        "struct.unpack" => {
            let Some(ty) = cx.colon_type() else {
                return ConvertResult::Success;
            };
            let Some(Type::Aggregate {
                kind: crate::parser::ir::types::AggKind::Struct,
                fields,
                ..
            }) = cx.type_of(ty)
            else {
                let (at, found) = (cx.at(), cx.type_string(ty));
                cx.error(
                    at,
                    TypeMismatch::diag("the operand", name, &found, "a struct type"),
                );
                cx.results(&[TypeId::POISON]);
                return ConvertResult::Success;
            };
            if let Some(&s) = op_uses(cx).first() {
                cx.operand(s, Some(ty));
            }
            attrs(cx);
            let tys: Vec<TypeId> = fields.iter().map(|f: &Field| f.ty).collect();
            cx.results(&tys);
        }
        "layout.cache_line" | "layout.cache_pad" | "layout.cache_size" => {
            attrs(cx);
            cx.results(&[index]);
        }
        "layout.size_of" | "layout.align_of" | "layout.offset_of" => {
            let Some(ty) = cx.colon_type() else {
                return ConvertResult::Success;
            };
            let attr = cx.type_attr(ty);
            cx.set_attr("type", attr);
            if name == "layout.offset_of" {
                if let Some(node) = cx.find_all(NodeKind::Name).last().copied() {
                    let text = cx.name_text(node);
                    let at = cx.at();
                    let id = cx.string_id(&text);
                    let known = matches!(cx.type_of(ty), Some(Type::Aggregate { fields, .. }) if fields.iter().any(|f| f.name == id));
                    if !known {
                        let agg = cx.type_string(ty);
                        cx.error(at, UnknownField::diag(&text, &agg));
                    }
                    let a = cx.str_attr(&text);
                    cx.set_attr("field", a);
                }
            }
            attrs(cx);
            cx.results(&[index]);
        }
        _ => return ConvertResult::Skip,
    }
    ConvertResult::Success
}

fn attr<'c>(ctx: &'c Context, module: &Module, op: &Op, key: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            ctx.get_attr(*v)
        }
        _ => None,
    }
}

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
) -> Option<fmt::Result> {
    let name = module.get_string(op.name);
    let n = op.operands.len();
    let operand_ty = |i: usize| module.value(op.operands[i].value).ty;
    Some(match name {
        "struct.unpack" if n == 1 => (|| {
            write!(w, "{name} ")?;
            w.write_uses(module, &op.operands)?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, operand_ty(0))
        })(),
        "layout.cache_line" | "layout.cache_pad" | "layout.cache_size" if n == 0 => (|| {
            w.write_str(name)?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")
        })(),
        "layout.size_of" | "layout.align_of" if n == 0 => {
            let AttrValue::Type(ty, _) = attr(ctx, module, op, "type")? else {
                return None;
            };
            (|| {
                write!(w, "{name}")?;
                w.write_extra_attrs(ctx, module, op.attrs, &["type"], " ")?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, *ty)
            })()
        }
        "layout.offset_of" if n == 0 => {
            let AttrValue::Type(ty, _) = attr(ctx, module, op, "type")? else {
                return None;
            };
            let AttrValue::Str(field, _) = attr(ctx, module, op, "field")? else {
                return None;
            };
            (|| {
                write!(w, "layout.offset_of ")?;
                w.write_name(module.get_string(*field))?;
                w.write_extra_attrs(ctx, module, op.attrs, &["type", "field"], " ")?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, *ty)
            })()
        }
        _ => return None,
    })
}

/// `layout.size_of`, `layout.align_of` and `layout.offset_of` of a type with a layout become an
/// `index` constant. A generic parameter has none yet: the op waits for the specialization.
pub(crate) fn add_layout_patterns(patterns: &mut crate::parser::rewrite::PatternSet) {
    use crate::parser::{
        ir::{layout, loc::TokenSpanIndex},
        rewrite::OpSpec,
    };
    // the size in bytes of cache level `{level = N}` of the target (0 when it has no such level)
    patterns
        .on("layout.cache_size")
        .named("fold-cache-size")
        .run(|rw, op| {
            let level = rw.m().int_attr(op, "level").and_then(|n| n.to_u64())?;
            let size = rw
                .module()
                .target
                .cache_levels()
                .iter()
                .find(|l| u64::from(l.level) == level)
                .map_or(0, |l| l.size) as i128;
            let index = rw.ctx().intern_type(Type::Index);
            let id = rw.module().intern_int(size);
            let inner = rw
                .ctx()
                .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed {
                value: inner,
                ty: index,
                span: TokenSpanIndex::INVALID,
            });
            let made = rw.create_before(
                op,
                OpSpec::new("arith.constant")
                    .result(index)
                    .attr("value", typed),
            );
            let c = rw.results(made)[0];
            rw.replace(op, &[c])
        });
    // the target's cache line, and how far apart threads should keep their data
    for (op_name, padded) in [("layout.cache_line", false), ("layout.cache_pad", true)] {
        patterns
            .on(op_name)
            .named("fold-cache-line")
            .run(move |rw, op| {
                let target = &rw.module().target;
                let value = if padded {
                    target.false_sharing_bytes()
                } else {
                    target.cache_line_bytes()
                } as i128;
                let index = rw.ctx().intern_type(Type::Index);
                let id = rw.module().intern_int(value);
                let inner = rw
                    .ctx()
                    .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(AttrValue::Typed {
                    value: inner,
                    ty: index,
                    span: TokenSpanIndex::INVALID,
                });
                let made = rw.create_before(
                    op,
                    OpSpec::new("arith.constant")
                        .result(index)
                        .attr("value", typed),
                );
                let c = rw.results(made)[0];
                rw.replace(op, &[c])
            });
    }
    for (op_name, which) in [
        ("layout.size_of", 0),
        ("layout.align_of", 1),
        ("layout.offset_of", 2),
    ] {
        patterns
            .on(op_name)
            .named("fold-layout")
            .run(move |rw, op| {
                let AttrValue::Type(ty, _) = rw.m().attr(op, "type")? else {
                    return None;
                };
                let ty = *ty;
                let value: u64 = match which {
                    0 => layout::layout_of(rw.module(), rw.ctx(), ty)?.size,
                    1 => layout::layout_of(rw.module(), rw.ctx(), ty)?.align,
                    _ => {
                        let AttrValue::Str(field, _) = rw.m().attr(op, "field")? else {
                            return None;
                        };
                        let at = rw
                            .ctx()
                            .get_type(ty)?
                            .field_index(rw.module(), rw.module().get_string(*field))?;
                        *layout::field_offsets(rw.module(), rw.ctx(), ty)?.get(at)?
                    }
                };
                let index = rw.ctx().intern_type(Type::Index);
                let id = rw.module().intern_int(i128::from(value));
                let inner = rw
                    .ctx()
                    .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(AttrValue::Typed {
                    value: inner,
                    ty: index,
                    span: TokenSpanIndex::INVALID,
                });
                let made = rw.create_before(
                    op,
                    OpSpec::new("arith.constant")
                        .result(index)
                        .attr("value", typed),
                );
                let c = rw.results(made)[0];
                rw.replace(op, &[c])
            });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::{round_trip, run},
    };

    fn after(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    const T: &str = "tuple<i32, f32>";
    const S: &str = "struct<a: i8, b: i32>";

    #[test]
    fn a_tuple_is_a_struct_with_positional_fields_and_prints_as_one() {
        let text = round_trip(&format!(
            "func.func @f(%x: i32, %y: f32) -> f32 {{\n %t = struct.make %x, %y : {T}\n %b = struct.extract %t, 1 : {T}\n %u = struct.insert %x into %t, 0 : {T}\n \
            %p, %q = struct.unpack %u : {T}\n func.return %b : f32\n}}"
        ));
        for line in [
            "struct.make %x, %y : tuple<i32, f32>",
            "struct.extract %t, 1 : tuple<i32, f32>",
            "struct.insert %x into %t, 0 : tuple<i32, f32>",
            "struct.unpack %u : tuple<i32, f32>",
        ] {
            assert!(text.contains(line), "{line}: {text}");
        }
        // no word is the language's layout and prints with none (`reorder` reads as it); `c` is C's and is kept
        let text = round_trip("func.func private @f(struct<a: i8, b: i32>, struct<reorder, a: i8, b: i32>, struct<c, a: i8, b: i32>)");
        assert_eq!(text.matches("struct<a: i8, b: i32>").count(), 2, "{text}");
        assert_eq!(text.matches("struct<c, a: i8, b: i32>").count(), 1, "{text}");
        // the same type, written as a struct with positions for names (a tuple is a struct: the language's layout)
        let text = round_trip("func.func private @f(struct<0: i32, 1: f32>, tuple<i32, f32>)");
        assert!(text.matches("tuple<i32, f32>").count() == 2, "{text}");
        // with a layout word first, as a struct has it: `tuple<c, ...>` is `struct<c, 0: ...>`, and an `!llvm.struct` is one
        let text = round_trip("func.func private @f(struct<c, 0: i32, 1: f32>, tuple<c, i32, f32>, !llvm.struct<(i32, f32)>, tuple<i32, f32>, tuple<reorder, i32, f32>)");
        assert_eq!(text.matches("tuple<c, i32, f32>").count(), 3, "{text}");
        assert_eq!(text.matches("tuple<i32, f32>").count(), 2, "{text}");
        let text = round_trip("func.func private @f(tuple<packed, i3, i5>)");
        assert!(text.contains("tuple<packed, i3, i5>"), "{text}");
        // and with the layout of a struct
        let text = after(
            &format!(
                "func.func @f() -> index {{\n %o = layout.offset_of 1 : {T}\n func.return %o : index\n}}"
            ),
            "simplify, verify-structure, verify-types",
        );
        assert!(text.contains("arith.constant 4 : index"), "{text}");
    }

    #[test]
    fn a_struct_is_taken_apart_into_its_fields() {
        let text = round_trip(&format!(
            "func.func @f(%s: {S}) -> i32 {{\n %a, %b = struct.unpack %s : {S}\n func.return %b : i32\n}}"
        ));
        assert!(
            text.contains("struct.unpack %s : struct<a: i8, b: i32>"),
            "{text}"
        );
    }

    #[test]
    fn mistakes_in_the_new_ops_are_reported() {
        for bad in [
            format!("%t = struct.make %x : {T}"),
            format!("%v = struct.extract %t, 5 : {T}"),
            format!("%v = struct.extract %t, 0 : {S}"),
            format!("%n = layout.offset_of nope : {S}"),
            format!("%a = struct.unpack %t : {S}"),
        ] {
            let c = run(&format!(
                "func.func @f(%x: i32, %t: {T}) {{\n {bad}\n func.return\n}}"
            ));
            assert!(c.has_error, "{bad}");
        }
    }

    #[test]
    fn the_layout_of_a_concrete_type_folds_to_a_constant() {
        let text = after(
            &format!(
                "func.func @f() -> index {{\n %s = layout.size_of : {S}\n %a = layout.align_of : {S}\n %o = layout.offset_of b : {S}\n %x = arith.addi %s, %a : index\n %y = arith.addi %x, %o : index\n func.return %y : index\n}}"
            ),
            "simplify, verify-structure, verify-types",
        );
        // 8 + 4 + 4, as constants
        assert!(!text.contains("layout."), "{text}");
        assert!(
            text.contains("arith.constant 8 : index") && text.contains("arith.constant 4 : index"),
            "{text}"
        );
    }

    #[test]
    fn what_was_just_made_is_not_taken_apart_again() {
        let text = after(
            &format!(
                "func.func @f(%x: i32, %y: f32) -> f32 {{\n %t = struct.make %x, %y : {T}\n %b = struct.extract %t, 1 : {T}\n %p, %q = struct.unpack %t : {T}\n %s = struct.make %x, %x : struct<a: i32, b: i32>\n \
             %c, %d = struct.unpack %s : struct<a: i32, b: i32>\n %e = arith.addi %c, %d : i32\n func.return %b : f32\n}}"
            ),
            "simplify, verify-structure, verify-types",
        );
        assert!(!text.contains("struct."), "{text}");
    }

    #[test]
    fn the_address_of_a_field_is_a_gep_by_its_position_and_stays_one() {
        let src = format!(
            "func.func @f(%p: !llvm.ptr) -> !llvm.ptr {{\n %q = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, {S}\n func.return %q : !llvm.ptr\n}}"
        );
        let text = round_trip(&src);
        assert!(
            text.contains(&format!("llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, {S}")),
            "{text}"
        );
        // the layout moves it by the offset where it runs (the VM, and the JIT as a byte offset): lowering leaves it as it is
        let text = after(&src, "lower, verify-structure, verify-types");
        assert!(text.contains("llvm.getelementptr %p[0, 1]"), "{text}");
        // a union's parts are all at 0
        let text = after(
            "func.func @f(%p: !llvm.ptr) -> !llvm.ptr {\n %q = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, union<i: i32, f: f64>\n func.return %q : !llvm.ptr\n}",
            "lower, verify-structure, verify-types",
        );
        assert!(text.contains("llvm.getelementptr %p[0, 1]"), "{text}");
    }

    #[test]
    fn the_cache_line_is_the_targets() {
        let src = "func.func @f() -> (index, index) {\n %l = layout.cache_line\n %p = layout.cache_pad\n func.return %l, %p : index, index\n}";
        for (target, line, pad) in [
            ("x86_64-unknown-linux-gnu", 64, 128),
            ("aarch64-apple-darwin", 128, 128),
            ("s390x-ibm-linux-gnu", 256, 256),
            ("riscv64-unknown-linux-gnu", 64, 64),
        ] {
            let mut c = run(src);
            assert!(!c.has_error, "{}", c.diagnostics);
            c.module.target = target.parse().unwrap();
            let capture = StringConsumer::new();
            let consumer: Arc<dyn Consumer> = capture.clone();
            let codes = dark_lang_diagnostics::code_registry();
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let mut manager = PassManager::new();
            manager.set_pipeline(Pipeline::parse("simplify", &registry).unwrap());
            manager
                .run(&c.ctx, &mut c.module, &consumer, &codes)
                .expect("folds");
            let mut text = String::new();
            crate::parser::ir::dumper::Writer::new(&mut text)
                .write_module(&c.ctx, &c.module)
                .expect("prints");
            assert!(
                !text.contains("layout.")
                    && text.contains(&format!("arith.constant {line} : index"))
                    && text.contains(&format!("arith.constant {pad} : index")),
                "{target}: {text}"
            );
        }
    }

    #[test]
    fn the_size_of_a_cache_level_is_the_targets() {
        let src = "func.func @f() -> (index, index, index) {\n %a = layout.cache_size {level = 1}\n %b = layout.cache_size {level = 3}\n %c = layout.cache_size {level = 9}\n func.return %a, %b, %c : index, index, index\n}";
        let mut c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        c.module.target = "x86_64-unknown-linux-gnu".parse().unwrap();
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse("simplify", &registry).unwrap());
        manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .expect("folds");
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(
            !text.contains("layout.")
                && text.contains("arith.constant 32768 : index")
                && text.contains("arith.constant 8388608 : index")
                && text.contains("arith.constant 0 : index"),
            "{text}"
        );
    }
}
