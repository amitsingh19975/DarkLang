//! The declarative engine through a small dialect whose ops use every feature of the format
//! language.
//!
//! | op | format |
//! |---|---|
//! | `decl.neg`    | `$x attr-dict : type($x)` |
//! | `decl.cast`   | `$in : type($in) to type($out)` |
//! | `decl.cmp`    | `$ab : type($ab)` -> `i1` shaped like the operands |
//! | `decl.load`   | `$m[$idx] : type($m)` -> the element, indices are `index` |
//! | `decl.put`    | `$v into $m[$idx] : type($m)` (no result) |
//! | `decl.idx`    | `$i : type($i)` -> `index`, with an `index` constraint |
//! | `decl.sum`    | `$xs : type($xs)` any number of operands of one type |
//! | `decl.fn`     | `( $args ) : type($args) -> type($r)` |

use std::sync::Arc;

use super::convert::run;
use crate::parser::convert::dialect::{ConvertResult, IrConverter, OpConv};
use crate::parser::{
    cst::{
        dialect::{CstParserResult, IrCstParser},
        parser::Parser,
    },
    declarative::{
        Arity, Constraint, Declarative, OpSpec, OperandSpec, ResultSpec, TypeRule, convert, dump,
        format::compile, parse,
    },
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

const X: OperandSpec = OperandSpec {
    name: "x",
    arity: Arity::One,
    constraint: Constraint::Any,
    ty: TypeRule::Free,
};

static NEG: OpSpec = OpSpec {
    name: "decl.neg",
    operands: &[X],
    results: &[ResultSpec {
        name: "r",
        ty: TypeRule::Same("x"),
        constraint: Constraint::Any,
    }],
    format: "$x attr-dict : type($x)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static CAST: OpSpec = OpSpec {
    name: "decl.cast",
    operands: &[OperandSpec { name: "in", ..X }],
    results: &[ResultSpec {
        name: "out",
        ty: TypeRule::Free,
        constraint: Constraint::Any,
    }],
    format: "$in : type($in) to type($out)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static CMP: OpSpec = OpSpec {
    name: "decl.cmp",
    operands: &[OperandSpec {
        name: "ab",
        arity: Arity::Exactly(2),
        constraint: Constraint::IntLike,
        ty: TypeRule::Free,
    }],
    results: &[ResultSpec {
        name: "r",
        ty: TypeRule::BoolLike("ab"),
        constraint: Constraint::Any,
    }],
    format: "$ab : type($ab)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static LOAD: OpSpec = OpSpec {
    name: "decl.load",
    operands: &[
        OperandSpec { name: "m", ..X },
        OperandSpec {
            name: "idx",
            arity: Arity::Variadic,
            constraint: Constraint::Index,
            ty: TypeRule::Index,
        },
    ],
    results: &[ResultSpec {
        name: "r",
        ty: TypeRule::Element("m"),
        constraint: Constraint::Any,
    }],
    format: "$m[$idx] : type($m)",
    flags: OpFlags::MAY_LOAD,
    hidden: &[],
    type_attrs: &[],
};

static PUT: OpSpec = OpSpec {
    name: "decl.put",
    operands: &[
        OperandSpec { name: "v", ..X },
        OperandSpec { name: "m", ..X },
        OperandSpec {
            name: "idx",
            arity: Arity::Variadic,
            constraint: Constraint::Index,
            ty: TypeRule::Index,
        },
    ],
    results: &[],
    format: "$v into $m[$idx] : type($m)",
    flags: OpFlags::MAY_STORE,
    hidden: &[],
    type_attrs: &[],
};

static IDX: OpSpec = OpSpec {
    name: "decl.idx",
    operands: &[OperandSpec {
        name: "i",
        constraint: Constraint::Index,
        ..X
    }],
    results: &[ResultSpec {
        name: "r",
        ty: TypeRule::Index,
        constraint: Constraint::Any,
    }],
    format: "$i : type($i)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static SUM: OpSpec = OpSpec {
    name: "decl.sum",
    operands: &[OperandSpec {
        name: "xs",
        arity: Arity::Variadic,
        constraint: Constraint::IntLike,
        ty: TypeRule::Free,
    }],
    results: &[ResultSpec {
        name: "r",
        ty: TypeRule::Same("xs"),
        constraint: Constraint::Any,
    }],
    format: "$xs : type($xs)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static FN: OpSpec = OpSpec {
    name: "decl.fn",
    operands: &[OperandSpec {
        name: "args",
        arity: Arity::Variadic,
        constraint: Constraint::Any,
        ty: TypeRule::Free,
    }],
    results: &[ResultSpec {
        name: "r",
        ty: TypeRule::Free,
        constraint: Constraint::Any,
    }],
    format: "( $args ) : type($args) -> type($r)",
    flags: OpFlags::empty(),
    hidden: &[],
    type_attrs: &[],
};

static ALL: &[&OpSpec] = &[&NEG, &CAST, &CMP, &LOAD, &PUT, &IDX, &SUM, &FN];

#[derive(Debug, Default)]
pub struct DeclDialect;

impl Declarative for DeclDialect {
    fn spec(&self, name: &str) -> Option<&'static OpSpec> {
        ALL.iter().copied().find(|s| s.name == name)
    }
}

impl IrDialect for DeclDialect {
    fn name(&self) -> &'static str {
        "decl"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("decl.")]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        self.spec(name).map_or(OpFlags::empty(), |s| s.flags)
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn IrConverter> {
        Some(self)
    }

    fn dump(
        &self,
        w: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        let crate::parser::ir::dumper::DumpItem::Operation(op) = item else {
            return None;
        };
        let spec = self.spec(module.get_string(op.name))?;
        dump(w, ctx, module, op, spec)
    }
}

impl IrCstParser for DeclDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match self.spec(name) {
            Some(spec) => parse(p, spec),
            None => CstParserResult::Skip,
        }
    }
}

impl IrConverter for DeclDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match self.spec(name) {
            Some(spec) => {
                convert(cx, spec);
                ConvertResult::Success
            }
            None => ConvertResult::Skip,
        }
    }
}

fn run_decl(src: &str) -> super::convert::Converted {
    super::convert::run_with(src, Arc::new(DeclDialect))
}

fn ok(src: &str) -> String {
    let c = run_decl(src);
    assert!(!c.has_error, "{}", c.diagnostics);
    // reparse the dump: a fixed point
    let again = run_decl(&c.text);
    assert!(!again.has_error, "{}\n{}", c.text, again.diagnostics);
    assert_eq!(c.text, again.text);
    c.text
}

fn func(body: &str) -> String {
    format!("func.func @f(%a: i32, %b: i32, %x: f32, %i: index, %m: memref<4xf32>) {{\n{body}\n}}")
}

mod formats {
    use super::*;

    #[test]
    fn every_spec_is_consistent() {
        for spec in ALL {
            let items = compile(spec.format);
            for it in &items {
                match &it.elem {
                    crate::parser::declarative::format::Elem::Var(n) => {
                        assert!(
                            spec.operands.iter().any(|o| o.name == n),
                            "{}: ${n}",
                            spec.name
                        )
                    }
                    crate::parser::declarative::format::Elem::Type(n) => assert!(
                        spec.operands.iter().any(|o| o.name == n)
                            || spec.results.iter().any(|r| r.name == n),
                        "{}: type({n})",
                        spec.name
                    ),
                    _ => {}
                }
            }
            for o in spec.operands {
                assert!(
                    items.iter().any(|i| i.elem
                        == crate::parser::declarative::format::Elem::Var(o.name.to_owned())),
                    "{}: operand {} is not in the format",
                    spec.name,
                    o.name
                );
            }
        }
    }
}

mod ops {
    use super::*;

    #[test]
    fn unary_with_an_attribute_dictionary() {
        let t = ok(&func(
            " %r = decl.neg %a {k = 1} : i32\n %s = decl.neg %x : f32",
        ));
        assert!(t.contains("%r = decl.neg %a {k = 1} : i32"), "{t}");
        assert!(t.contains("%s = decl.neg %x : f32"), "{t}");
    }

    #[test]
    fn two_types_in_one_clause() {
        let t = ok(&func(" %c = decl.cast %a : i32 to i64"));
        assert!(t.contains("%c = decl.cast %a : i32 to i64"), "{t}");
        // the result type is the second one written
        ok(&func(
            " %c = decl.cast %a : i32 to i64\n %d = decl.neg %c : i64",
        ));
    }

    #[test]
    fn a_result_shaped_like_the_operands() {
        let t = ok(
            "func.func @f(%v: vector<4xi32>) {\n %c = decl.cmp %v, %v : vector<4xi32>\n %d = decl.neg %c : vector<4xi1>\n}",
        );
        assert!(t.contains("%c = decl.cmp %v, %v : vector<4xi32>"), "{t}");
        ok(&func(" %c = decl.cmp %a, %b : i32\n %d = decl.neg %c : i1"));
    }

    #[test]
    fn element_types_and_glued_brackets() {
        let t = ok(&func(
            " %e = decl.load %m[%i] : memref<4xf32>\n %f = decl.neg %e : f32",
        ));
        assert!(t.contains("%e = decl.load %m[%i] : memref<4xf32>"), "{t}");
    }

    #[test]
    fn keywords() {
        let t = ok(&func(" decl.put %x into %m[%i] : memref<4xf32>"));
        assert!(t.contains("decl.put %x into %m[%i] : memref<4xf32>"), "{t}");
    }

    #[test]
    fn fixed_result_types_and_constraints() {
        ok(&func(" %r = decl.idx %i : index"));
        let c = run_decl(&func(" %r = decl.idx %a : i32"));
        assert!(c.diagnostics.contains("error[E051]"), "{}", c.diagnostics);
    }

    #[test]
    fn variadic_operands() {
        ok(&func(" %r = decl.sum %a, %b, %a : i32"));
        ok(&func(" %r = decl.sum : i32"));
    }

    #[test]
    fn arrows_and_parentheses() {
        let t = ok(&func(" %r = decl.fn ( %a, %b ) : i32 -> f32"));
        assert!(t.contains("%r = decl.fn ( %a, %b ) : i32 -> f32"), "{t}");
    }

    #[test]
    fn constraints_are_checked_once_per_entry() {
        let c = run_decl(&func(" %r = decl.cmp %x, %x : f32"));
        assert_eq!(
            c.diagnostics.matches("error[E051]").count(),
            1,
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn operand_counts() {
        let c = run_decl(&func(" %r = decl.cmp %a : i32"));
        assert!(c.diagnostics.contains("error[E052]"), "{}", c.diagnostics);
    }

    #[test]
    fn operands_get_the_resolved_types() {
        let c = run_decl(&func(" %r = decl.neg %x : i32"));
        assert!(c.diagnostics.contains("error[E051]"), "{}", c.diagnostics);
    }

    #[test]
    fn flags_come_from_the_spec() {
        let c = run_decl(&func(" %e = decl.load %m[%i] : memref<4xf32>"));
        let f = c.module.body_ops(c.module.root).next().unwrap();
        let op = c.module.body_ops(f).next().unwrap();
        assert!(c.module.op(op).flags.contains(OpFlags::MAY_LOAD));
    }

    #[test]
    fn truncated_inputs_do_not_panic() {
        let src = func(
            " %e = decl.load %m[%i] : memref<4xf32>\n decl.put %x into %m[%i] : memref<4xf32>\n %c = decl.cast %a : i32 to i64",
        );
        for end in 0..=src.len() {
            if src.is_char_boundary(end) {
                let _ = run_decl(&src[..end]);
            }
        }
    }

    #[test]
    fn unused() {
        let _ = run("");
    }
}
