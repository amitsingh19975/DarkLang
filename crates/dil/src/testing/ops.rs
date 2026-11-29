//! Operations: the generic form, custom ops through the test dialect (`testing/dialect.rs`),
//! regions and blocks, locations, and recovery.

use crate::parser::cst::CstOps;
use super::*;
use crate::parser::cst::node::{NodeKind as K, OpKind};

/// Every `Op` node, in creation order.
fn ops(p: &Parsed) -> Vec<NodeId> {
    p.nodes(K::Op)
}

fn op_kind(p: &Parsed, op: NodeId) -> OpKind {
    p.cst.op_info(op).expect("an op node carries OpInfo").kind
}

/// Text of the op's name (`test . binary`, `"foo.op"`).
fn op_name(p: &Parsed, op: NodeId) -> String {
    let name = p
        .cst
        .children_of(op)
        .iter()
        .find_map(|c| match c {
            CstChild::Node(n) if p.cst.node(n).kind == K::Name => Some(n),
            _ => None,
        })
        .expect("an op has a name");
    p.text(name)
}

mod generic_form {
    use super::*;

    #[test]
    fn minimal() {
        assert_shape(
            "\"d.op\"() : () -> ()",
            "(Module (Op (Name \"d.op\") (OperandList ( )) \
             (TypeSign : (FuncType (ExprList ( )) -> (ExprList ( ))))))",
        );
    }

    #[test]
    fn operands_results_and_types() {
        assert_shape(
            "%r = \"arith.addi\"(%a, %b) : (i32, i32) -> i32",
            "(Module (Op (ResultBindList (ValueDef % r) =) (Name \"arith.addi\") \
             (OperandList ( (ValueUse % a) , (ValueUse % b) )) \
             (TypeSign : (FuncType (ExprList ( (BuiltinType (Name i32)) , (BuiltinType (Name i32)) )) \
             -> (BuiltinType (Name i32))))))",
        );
    }

    #[test]
    fn result_groups_and_members() {
        let p = parse_ok(
            "%r:2 = \"d.split\"(%x) : (i64) -> (i32, i32)\n%s = \"d.add\"(%r#0, %r#1) : (i32, i32) -> i32",
        );
        assert_eq!(p.count(K::ValueDef), 2);
        let uses: Vec<_> = p
            .nodes(K::ValueUse)
            .into_iter()
            .map(|n| p.text(n))
            .collect();
        assert_eq!(uses, ["% x", "% r # 0", "% r # 1"]);
        let defs: Vec<_> = p
            .nodes(K::ValueDef)
            .into_iter()
            .map(|n| p.text(n))
            .collect();
        assert_eq!(defs, ["% r : 2", "% s"]);
    }

    #[test]
    fn several_results() {
        let p = parse_ok("%a, %b, %c = \"d.three\"() : () -> (i32, i32, i32)");
        assert_eq!(p.count(K::ValueDef), 3);
        assert_eq!(p.count(K::ResultBindList), 1);
    }

    #[test]
    fn every_optional_part_in_order() {
        let p = parse_ok(
            "%x = \"d.op\"(%a)[^bb1(%y : i32), ^bb2] <{p = 1}> ({ ^bb0(%z: i32): \"d.t\"() : () -> () }) \
             {k = 2} : (i32) -> i32 loc(\"f\":1:2)",
        );
        assert_eq!(p.count(K::SuccessorList), 1);
        assert_eq!(p.count(K::Successor), 2);
        assert_eq!(p.count(K::Properties), 1);
        assert_eq!(p.count(K::RegionList), 1);
        assert_eq!(p.count(K::Region), 1);
        assert_eq!(p.count(K::Loc), 1);
        assert_eq!(ops(&p).len(), 2, "the op and the one inside its region");
    }

    #[test]
    fn several_regions() {
        let p = parse_ok(
            "\"d.if\"(%c) ({ \"d.a\"() : () -> () }, { \"d.b\"() : () -> () }) : (i1) -> ()",
        );
        assert_eq!(p.count(K::Region), 2);
        assert_eq!(p.count(K::RegionList), 1);
    }

    #[test]
    fn attribute_dictionary_alone_and_dialect_attributes_inside() {
        let p = parse_ok(
            "%v = \"d.op\"() {map = #affine.map<(d0) -> (d0)>, t = i32, s = @f} : () -> i32",
        );
        assert_eq!(p.count(K::AttrDict), 1);
        assert_eq!(p.count(K::AttrDialect), 1);
    }

    #[test]
    fn unregistered_dialects_are_fine() {
        let p = parse_ok("%x = \"mydialect.thing\"(%a) {tag = \"x\"} : (i32) -> f32");
        let op = ops(&p)[0];
        assert!(matches!(op_kind(&p, op), OpKind::Unknown(_)));
    }

    #[test]
    fn registered_dialects_are_marked_known() {
        let p = parse_ok("\"test.whatever\"() : () -> ()");
        assert!(matches!(op_kind(&p, ops(&p)[0]), OpKind::Known { .. }));
    }

    #[test]
    fn a_dotted_name_in_quotes_is_one_token() {
        let p = parse_ok("\"a.b.c.d\"() : () -> ()");
        assert_eq!(op_name(&p, ops(&p)[0]), "\"a.b.c.d\"");
    }
}

mod custom_form {
    use super::*;

    #[test]
    fn binary_with_attribute_dictionary() {
        assert_shape(
            "%r = test.binary %a, %b : i32",
            "(Module (Op (ResultBindList (ValueDef % r) =) (Name test . binary) \
             (OperandList (ValueUse % a) , (ValueUse % b)) (TypeSign : (BuiltinType (Name i32)))))",
        );
        let p = parse_ok("%r = test.binary %a, %b {fast = true} : i32");
        assert_eq!(p.count(K::AttrDict), 1);
    }

    #[test]
    fn constant_with_its_own_type() {
        let p = parse_ok("%c = test.const 42 : i32");
        // the dialect owns the `:`: the literal has no type suffix of its own
        assert_eq!(p.count(K::Literal), 1);
        assert_eq!(p.count(K::TypeSign), 1);
        assert_eq!(p.count(K::BuiltinType), 1);
    }

    #[test]
    fn keyword_operand() {
        let p = parse_ok("%b = test.cmp slt, %x, %y : i32");
        assert_eq!(p.count(K::ValueUse), 2);
    }

    #[test]
    fn bracketed_operands() {
        let p = parse_ok("%v = test.load %m[%i, %j] : memref<4x4xf32>");
        assert_eq!(p.count(K::OperandList), 1);
        assert_eq!(p.count(K::ValueUse), 3);
        assert_eq!(p.count(K::ShapeDims), 1);
    }

    #[test]
    fn successors() {
        let p = parse_ok("test.br ^bb1(%x, %y : i32, i64)");
        assert_eq!(p.count(K::Successor), 1);
        assert_eq!(p.count(K::BlockRef), 1);
        let p = parse_ok("test.cond_br %c, ^yes(%a : i32), ^no");
        assert_eq!(p.count(K::Successor), 2);
    }

    #[test]
    fn function_like_op() {
        let p = parse_ok(
            "test.func private @f(%a: i32 {llvm.noalias}, %b: f32) -> (i32, f32) attributes {x} { ^bb0: test.noop }",
        );
        assert_eq!(p.count(K::Visibility), 1);
        assert_eq!(p.count(K::ParamItem), 2);
        assert_eq!(p.count(K::SymboldRef), 1);
        assert_eq!(p.count(K::Region), 1);
    }

    #[test]
    fn function_without_optional_parts() {
        let p = parse_ok("test.func @f() { test.noop }");
        assert_eq!(p.count(K::Visibility), 0);
        assert_eq!(p.count(K::ParamItem), 0);
    }

    #[test]
    fn loop_with_induction_variable() {
        let p = parse_ok("test.for %i = %lb to %ub step %s { test.noop }");
        assert_eq!(p.count(K::ValueDef), 1);
        assert_eq!(p.count(K::ValueUse), 3);
        let p = parse_ok("test.for %i = %lb to %ub { test.noop }");
        assert_eq!(p.count(K::ValueUse), 2);
    }

    #[test]
    fn call_and_return() {
        let p = parse_ok("%r = test.call @f(%a, %b) : (i32, i32) -> i32\ntest.ret %r : i32");
        assert_eq!(p.count(K::SymboldRef), 1);
        assert_eq!(ops(&p).len(), 2);
    }

    #[test]
    fn module_with_and_without_a_name() {
        for src in [
            "module { }",
            "module @m { }",
            "module @m attributes {k = 1} { test.noop }",
        ] {
            let p = parse_ok(src);
            assert_eq!(p.count(K::Region), 1, "{src}");
            assert!(
                matches!(op_kind(&p, ops(&p)[0]), OpKind::Known { .. }),
                "{src}"
            );
        }
    }
}

/// An op ends where its parser stops; there is no terminator.
mod where_ops_end {
    use super::*;

    #[test]
    fn consecutive_ops_without_separators() {
        let p = parse_ok(
            "%a = test.binary %x, %y : i32 %b = test.binary %a, %a : i32 test.noop test.noop %c = test.const 1 : i64",
        );
        assert_eq!(ops(&p).len(), 5);
    }

    #[test]
    fn newlines_do_not_matter() {
        let one_line = parse_ok("%a = test.binary %x, %y : i32 test.ret %a : i32");
        let spread = parse_ok(
            "%a =\n  test.binary\n    %x,\n    %y\n  :\n  i32\ntest.ret\n  %a\n  :\n  i32\n",
        );
        assert_eq!(one_line.shape(), spread.shape());
    }

    #[test]
    fn an_op_without_operands_followed_by_another_op() {
        let p = parse_ok("test.ret test.ret test.noop");
        assert_eq!(ops(&p).len(), 3);
        // `test.ret` does not swallow the next op's name as an operand
        let p = parse_ok("test.ret %a : i32 test.ret");
        assert_eq!(ops(&p).len(), 2);
    }

    #[test]
    fn an_operand_list_stops_before_the_next_result_list() {
        // `%y = ...` is a new op, not another operand: there is no comma
        let p = parse_ok("test.ret %x %y = test.noop");
        assert_eq!(ops(&p).len(), 2);
        assert_eq!(p.count(K::ResultBindList), 1);
    }

    #[test]
    fn semicolons_are_ignored_between_ops() {
        let p = parse_ok("test.noop; test.noop;; test.noop");
        assert_eq!(ops(&p).len(), 3);
    }

    #[test]
    fn ops_between_aliases() {
        let p = parse_ok("#a = 1 test.noop !t = i32 %x = test.const 1 : i32 #b = 2");
        assert_eq!(ops(&p).len(), 2);
        assert_eq!(p.count(K::AttrAlias), 2);
        assert_eq!(p.count(K::TypeAlias), 1);
    }
}

/// Successor operand types repeat what the operands already say, so they are optional.
mod successor_types {
    use super::*;

    #[test]
    fn omitted() {
        let p = parse_ok("test.br ^bb1(%x)");
        assert_eq!(p.count(K::Successor), 1);
        assert_eq!(p.count(K::BuiltinType), 0);
    }

    #[test]
    fn several_operands_without_types() {
        let p = parse_ok("test.br ^bb1(%x, %y, %z)");
        assert_eq!(p.count(K::ValueUse), 3);
    }

    #[test]
    fn mixed_per_successor() {
        let p = parse_ok("test.cond_br %c, ^a(%x), ^b(%y : i32)");
        assert_eq!(p.count(K::Successor), 2);
        assert_eq!(p.count(K::BuiltinType), 1);
    }

    #[test]
    fn with_types_as_before() {
        let p = parse_ok("test.br ^bb1(%x, %y : i32, i64)");
        assert_eq!(p.count(K::BuiltinType), 2);
    }

    #[test]
    fn no_operands_at_all() {
        parse_ok("test.br ^bb1");
        parse_ok("test.br ^bb1()");
    }

    #[test]
    fn also_in_the_generic_form() {
        let p = parse_ok("\"d.br\"(%c)[^a(%x), ^b] : (i1) -> ()");
        assert_eq!(p.count(K::Successor), 2);
    }

    #[test]
    fn a_dangling_colon_still_needs_types() {
        let p = parse("test.br ^bb1(%x :)");
        assert!(p.has_error);
        assert_lossless(&p);
    }
}

/// `{` opens either an attribute dictionary or a region; the contents decide, and `#{` is
/// always a dictionary.
mod braces {
    use super::*;
    #[track_caller]
    fn scope(src: &str) -> Parsed {
        parse_ok(&format!("test.scope {src}"))
    }

    #[test]
    fn dictionary_then_region() {
        let p = scope("{ a = 1 } { test.noop }");
        assert_eq!(p.count(K::AttrDict), 1);
        assert_eq!(p.count(K::Region), 1);
    }

    #[test]
    fn region_alone() {
        let p = scope("{ test.noop }");
        assert_eq!(p.count(K::AttrDict), 0);
        assert_eq!(p.count(K::Region), 1);
    }

    #[test]
    fn empty_braces_are_an_empty_region() {
        let p = scope("{ }");
        assert_eq!(p.count(K::AttrDict), 0);
        assert_eq!(p.count(K::Region), 1);
        let p = scope("{}");
        assert_eq!(p.count(K::Region), 1);
    }

    #[test]
    fn an_empty_dictionary_needs_the_introducer() {
        let p = scope("#{ } { }");
        assert_eq!(p.count(K::AttrDict), 1);
        assert_eq!(p.count(K::Region), 1);
    }

    #[test]
    fn the_introducer_forces_a_dictionary() {
        let p = scope("#{ a = 1 } { test.noop }");
        assert_eq!(p.count(K::AttrDict), 1);
        let p = scope("#{ flag } {}");
        assert_eq!(p.count(K::AttrDict), 1);
        // and it settles the one case the contents cannot
        let p = scope("#{ llvm.noinline } { test.noop }");
        assert_eq!(p.count(K::AttrDict), 1);
        assert_eq!(p.count(K::Region), 1);
    }

    #[test]
    fn a_block_label_inside_means_a_region() {
        let p = scope("{ ^bb0: test.noop }");
        assert_eq!(p.count(K::AttrDict), 0);
        let p = scope("{ ^bb0(%a: i32): test.noop ^bb1: test.noop }");
        assert_eq!(p.count(K::Block), 2);
    }

    #[test]
    fn an_operation_inside_means_a_region() {
        for body in [
            "{ %x = test.const 1 : i32 }",
            "{ test.noop }",
            "{ \"d.op\"() : () -> () }",
            "{ module { } }",
            "{ %a, %b = \"d.two\"() : () -> (i32, i32) }",
        ] {
            let p = scope(body);
            assert_eq!(p.count(K::AttrDict), 0, "{body}");
            assert!(p.count(K::Region) >= 1, "{body}");
        }
    }

    #[test]
    fn keys_followed_by_equals_comma_or_close_mean_a_dictionary() {
        for dict in [
            "{ a = 1 }",
            "{ a }",
            "{ a, b }",
            "{ a, b = 2 }",
            "{ \"quoted key\" = 1 }",
            "{ \"k\" }",
            "{ llvm.align = 8 }",
            "{ llvm.noinline, other }",
            "{ true = 1 }",
            "{ 7 = 1 }",
        ] {
            let p = scope(&format!("{dict} {{ test.noop }}"));
            assert_eq!(p.count(K::AttrDict), 1, "{dict}");
            assert_eq!(p.count(K::Region), 1, "{dict}");
        }
    }

    #[test]
    fn a_lone_dotted_name_is_an_operation() {
        // `{ llvm.noinline }` reads as an op with no operands: use `#{ … }` for the attribute
        let p = parse("test.scope { llvm.noinline } { test.noop }");
        assert!(p.has_error, "the second `{{` is left over");
    }

    #[test]
    fn a_dictionary_with_dialect_attributes_inside() {
        let p = scope("{ map = #affine.map<(d0) -> (d0)>, ty = i32 } { test.noop }");
        assert_eq!(p.count(K::AttrDict), 1);
        assert_eq!(p.count(K::AttrDialect), 1);
    }

    #[test]
    fn errors_inside_either_reading_terminate() {
        for src in [
            "test.scope {",
            "test.scope { a",
            "test.scope { a =",
            "test.scope #{",
            "test.scope #",
            "test.scope { ^",
            "test.scope { ^bb0",
            "test.scope { a = } {",
            "test.scope #{ } {",
        ] {
            let p = parse(src);
            assert_lossless(&p);
        }
    }
}

mod regions_and_blocks {
    use super::*;

    #[test]
    fn empty_region() {
        let p = parse_ok("test.func @f() { }");
        assert_eq!(p.count(K::Region), 1);
    }

    #[test]
    fn unlabelled_entry_block() {
        let p = parse_ok("test.func @f() { test.noop test.noop }");
        assert_eq!(p.count(K::Block), 1);
        assert_eq!(p.count(K::BlockLabel), 0);
    }

    #[test]
    fn labelled_blocks_with_arguments() {
        let p = parse_ok(
            "test.func @f() {\n^entry: test.br ^loop(%z : i32)\n^loop(%i: i32, %acc: f32): test.br ^exit\n^exit: test.ret }",
        );
        assert_eq!(p.count(K::Block), 3);
        assert_eq!(p.count(K::BlockLabel), 3);
        assert_eq!(p.count(K::BlockArgList), 1);
        assert_eq!(p.count(K::BlockArg), 2);
    }

    #[test]
    fn entry_block_without_a_label_followed_by_labelled_blocks() {
        let p = parse_ok("test.func @f() { test.noop ^next: test.noop }");
        assert_eq!(p.count(K::Block), 2);
        assert_eq!(p.count(K::BlockLabel), 1);
    }

    #[test]
    fn numeric_block_names() {
        let p = parse_ok("test.func @f() { ^0: test.br ^1 ^1: test.ret }");
        assert_eq!(p.count(K::Block), 2);
    }

    /// `^` starts a label at a statement start and a reference inside an op: both in a row.
    #[test]
    fn successor_then_label() {
        let p = parse_ok("test.func @f() { ^a: test.br ^b(%x : i32) ^b(%y: i32): test.br ^a }");
        assert_eq!(p.count(K::Block), 2);
        assert_eq!(p.count(K::Successor), 2);
        assert_eq!(p.count(K::BlockLabel), 2);
    }

    #[test]
    fn nested_regions() {
        let p = parse_ok(
            "test.func @f() { test.for %i = %a to %b { test.for %j = %c to %d { test.noop } } }",
        );
        assert_eq!(p.count(K::Region), 3);
    }

    #[test]
    fn regions_in_the_generic_form_hold_custom_ops_and_the_reverse() {
        let p =
            parse_ok("\"d.outer\"() ({ test.func @f() { \"d.inner\"() : () -> () } }) : () -> ()");
        assert_eq!(p.count(K::Region), 2);
        assert_eq!(ops(&p).len(), 3);
    }

    #[test]
    fn typed_block_arguments_may_carry_locations() {
        let p = parse_ok("test.func @f() { ^bb0(%a: i32 loc(\"f\":1:2)): test.noop }");
        assert_eq!(p.count(K::Loc), 1);
        assert_eq!(p.count(K::BlockArg), 1);
    }
}

mod values {
    use super::*;

    fn uses(src: &str) -> Vec<String> {
        let p = parse_ok(src);
        p.nodes(K::ValueUse)
            .into_iter()
            .map(|n| p.text(n))
            .collect()
    }

    #[test]
    fn names_numbers_and_dotted_names() {
        assert_eq!(
            uses("test.ret %a, %0, %arg0, %x.y"),
            ["% a", "% 0", "% arg0", "% x . y"]
        );
    }

    #[test]
    fn result_group_members() {
        assert_eq!(uses("test.ret %r#0, %r#12"), ["% r # 0", "% r # 12"]);
    }

    #[test]
    fn a_hash_with_whitespace_is_not_a_member() {
        // `%a #1` would be an alias reference, not a group member: here it is junk after `%a`
        let p = parse("test.ret %a #b = 1");
        assert_eq!(p.count(K::AttrAlias), 1);
    }

    #[test]
    fn definitions_in_result_lists() {
        let p = parse_ok("%a, %b:2, %c = \"d.op\"() : () -> (i32, i32, i32, i32)");
        let defs: Vec<_> = p
            .nodes(K::ValueDef)
            .into_iter()
            .map(|n| p.text(n))
            .collect();
        assert_eq!(defs, ["% a", "% b : 2", "% c"]);
    }
}

mod locations {
    use super::*;

    #[track_caller]
    fn loc_count(src: &str, kind: K) -> usize {
        parse_ok(src).count(kind)
    }

    #[test]
    fn every_form() {
        assert_eq!(loc_count("test.noop loc(unknown)", K::LocUnknown), 1);
        assert_eq!(loc_count("test.noop loc(\"f.dil\":3:5)", K::LocFile), 1);
        assert_eq!(loc_count("test.noop loc(\"name\")", K::LocName), 1);
        assert_eq!(
            loc_count("test.noop loc(\"name\"(unknown))", K::LocUnknown),
            1
        );
        assert_eq!(
            loc_count(
                "test.noop loc(callsite(unknown at \"f\":1:2))",
                K::LocCallsite
            ),
            1
        );
        assert_eq!(
            loc_count(
                "test.noop loc(fused[\"a\", \"b\":1:2, unknown])",
                K::LocFused
            ),
            1
        );
        assert_eq!(
            loc_count("test.noop loc(fused<\"meta\">[unknown])", K::LocFused),
            1
        );
    }

    #[test]
    fn nested_locations() {
        let p =
            parse_ok("test.noop loc(callsite(callsite(\"a\" at \"b\") at fused[\"c\", \"d\"]))");
        assert_eq!(p.count(K::LocCallsite), 2);
        assert_eq!(p.count(K::LocFused), 1);
        assert_eq!(p.count(K::LocName), 4);
    }

    #[test]
    fn location_aliases() {
        let p =
            parse_ok("#l = loc(\"f.dil\":1:2) test.noop loc(#l) test.noop loc(fused[#l, unknown])");
        assert_eq!(p.count(K::LocRef), 2);
        assert_eq!(p.count(K::AttrRef), 2);
        // the alias itself is an attribute holding a location
        assert_eq!(p.count(K::Loc), 3);
    }

    #[test]
    fn on_generic_and_custom_ops() {
        let p = parse_ok(
            "%a = \"d.op\"() : () -> i32 loc(\"x\":1:1) %b = test.const 1 : i32 loc(\"y\":2:2)",
        );
        assert_eq!(p.count(K::Loc), 2);
    }

    #[test]
    fn a_name_that_merely_starts_with_loc_is_not_a_location() {
        // `locals` is a value name here, `loc` without parens is nothing special
        let p = parse_ok("test.ret %loc, %locals");
        assert_eq!(p.count(K::Loc), 0);
    }
}

mod unknown_ops {
    use super::*;

    #[test]
    fn unknown_op_in_a_registered_dialect_is_one_error() {
        let p = parse("test.nope %a, %b : i32\n%c = test.binary %a, %a : i32");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert!(p.diagnostics.contains("test.nope"), "{}", p.diagnostics);
        // recovery resumed at the next statement
        assert_eq!(ops(&p).len(), 2);
        assert!(matches!(op_kind(&p, ops(&p)[0]), OpKind::Unknown(_)));
        assert!(matches!(op_kind(&p, ops(&p)[1]), OpKind::Known { .. }));
    }

    #[test]
    fn suggests_the_closest_name() {
        let p = parse("%r = test.binry %a, %b : i32");
        assert!(p.diagnostics.contains("test.binary"), "{}", p.diagnostics);
    }

    #[test]
    fn unknown_dialect() {
        let p = parse("%x = nodialect.thing %a : i32\ntest.noop");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(ops(&p).len(), 2);
    }

    #[test]
    fn unknown_op_inside_a_region_does_not_end_it() {
        let p = parse("test.func @f() { test.nope %a : i32 test.noop }\ntest.noop");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(p.count(K::Region), 1);
        assert_eq!(ops(&p).len(), 4);
    }

    #[test]
    fn the_unknown_ops_operands_are_not_taken_for_statements() {
        // `%a, %b` is not a result list (no `=`), so recovery does not stop there
        let p = parse("test.nope %a, %b : i32 test.noop");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(ops(&p).len(), 2);
    }
}

mod errors {
    use super::*;

    #[track_caller]
    fn one_error(src: &str) -> Parsed {
        let p = parse(src);
        assert_eq!(p.error_count(), 1, "{src}\n{}", p.diagnostics);
        assert_lossless(&p);
        p
    }

    #[test]
    fn missing_equals_after_results() {
        let p = one_error("%a test.binary %x, %y : i32\ntest.noop");
        assert_eq!(ops(&p).len(), 2);
    }

    #[test]
    fn missing_type() {
        let p = one_error("%a = test.binary %x, %y\ntest.noop");
        assert_eq!(ops(&p).len(), 2);
    }

    #[test]
    fn missing_comma_between_operands_of_cond_br() {
        one_error("test.cond_br %c ^a, ^b\ntest.noop");
    }

    #[test]
    fn generic_form_without_a_type() {
        let p = one_error("\"d.op\"(%a)\ntest.noop");
        assert_eq!(ops(&p).len(), 2);
    }

    #[test]
    fn generic_form_with_a_non_function_type() {
        // the CST accepts any type; the converter requires a function type
        parse_ok("%a = \"d.op\"() : i32");
    }

    #[test]
    fn junk_between_ops_is_one_error_node() {
        let p = parse("test.noop ? ? ? test.noop");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_eq!(ops(&p).len(), 2);
    }

    #[test]
    fn junk_inside_a_region_resumes_at_the_next_statement() {
        let p = parse("test.func @f() { ? ? test.noop ^b: ? test.ret }");
        assert!(p.has_error);
        assert_eq!(p.count(K::Block), 2);
        assert_eq!(ops(&p).len(), 3);
        assert_lossless(&p);
    }

    #[test]
    fn missing_region_closer() {
        let p = parse("test.func @f() { test.noop\ntest.noop");
        assert!(p.has_error || !p.diagnostics.is_empty());
        assert_lossless(&p);
    }

    #[test]
    fn missing_region_where_one_is_required() {
        let p = parse("test.func @f()\ntest.noop");
        assert!(p.has_error);
        assert_eq!(ops(&p).len(), 2);
    }

    #[test]
    fn block_label_without_a_colon() {
        let p = parse("test.func @f() { ^bb0 test.noop }");
        assert!(p.has_error);
        assert_eq!(p.count(K::Block), 1);
    }

    #[test]
    fn bad_block_argument() {
        let p = parse("test.func @f() { ^bb0(%a): test.noop }");
        assert!(p.has_error);
        assert_lossless(&p);
    }

    #[test]
    fn a_stray_region_closer_at_the_top_level() {
        let p = parse("test.noop } test.noop");
        assert!(p.has_error);
        assert_eq!(ops(&p).len(), 2);
    }

    #[test]
    fn locations() {
        for src in [
            "test.noop loc(",
            "test.noop loc()",
            "test.noop loc(\"f\":)",
            "test.noop loc(callsite(unknown))",
            "test.noop loc(fused[)",
            "test.noop loc(bogus)",
        ] {
            let p = parse(src);
            assert!(p.has_error || !p.diagnostics.is_empty(), "{src}");
            assert_lossless(&p);
        }
    }

    #[test]
    fn errors_carry_the_ops_own_syntax_help() {
        // the innermost rule's help wins: a missing `:` is the op's, a missing type is the type's
        let p = parse("%r = test.binary %a %b : i32");
        assert!(
            p.diagnostics.contains("syntax: test.binary"),
            "{}",
            p.diagnostics
        );

        let p = parse("%r = test.binary %a, %b :");
        assert!(
            p.diagnostics.contains("a type is one of"),
            "{}",
            p.diagnostics
        );

        // (an unclosed `(` is repaired by the lexer first, so leave out the type instead)
        let p = parse("%r = \"d.op\"(%a)");
        assert!(p.diagnostics.contains("generic form"), "{}", p.diagnostics);

        let p = parse("test.func @f() { ^bb0 test.noop }");
        assert!(
            p.diagnostics.contains("a region is blocks in braces"),
            "{}",
            p.diagnostics
        );

        let p = parse("module @m attributes");
        assert!(
            p.diagnostics.contains("syntax: module"),
            "{}",
            p.diagnostics
        );

        let p = parse("test.noop loc(bogus)");
        assert!(
            p.diagnostics.contains("a location is one of"),
            "{}",
            p.diagnostics
        );
    }
}

mod termination {
    use super::*;

    #[track_caller]
    fn complete(src: &str) {
        let p = parse(src);
        assert_eq!(p.cst.node(p.root()).kind, K::Module, "{src:?}");
        assert_lossless(&p);
    }

    #[test]
    fn junk() {
        for src in [
            "%",
            "%a",
            "%a =",
            "%a, =",
            "%a:",
            "%a:2",
            "%a:2 =",
            "%a, %b",
            "\"",
            "\"d.op\"",
            "\"d.op\"(",
            "\"d.op\"()",
            "\"d.op\"() :",
            "\"d.op\"()[",
            "\"d.op\"() <{",
            "\"d.op\"() ({",
            "\"d.op\"() ({ ^",
            "test.",
            "test.noop ^",
            "test.br ^",
            "test.br ^bb(",
            "test.br ^bb(%x",
            "test.br ^bb(%x :",
            "^",
            "^a",
            "^a:",
            "{",
            "}",
            "(",
            ")",
            "[ ]",
            "module",
            "module {",
            "module @",
            "module @m attributes",
            "test.func",
            "test.func @",
            "test.func @f(",
            "test.func @f(%a",
            "test.func @f(%a:",
            "test.func @f() -> ",
            "test.for",
            "test.for %i",
            "test.for %i =",
            "test.for %i = %a to",
            "test.load %m[",
            "loc(",
            "test.noop loc",
            "test.noop loc(",
            "test.noop loc(callsite(",
        ] {
            complete(src);
        }
    }

    #[test]
    fn deeply_nested_regions_do_not_overflow_the_stack() {
        for depth in [150, 3_000] {
            let src = format!("{}{}", "test.func @f() { ".repeat(depth), "}".repeat(depth));
            let p = parse(&src);
            assert!(p.has_error, "depth {depth} should be rejected");
            assert_lossless(&p);

            let src = format!(
                "{}\"d.t\"() : () -> (){}",
                "\"d.op\"() ({ ".repeat(depth),
                " }) : () -> ()".repeat(depth)
            );
            let p = parse(&src);
            assert!(p.has_error, "depth {depth} should be rejected");
            assert_lossless(&p);
        }
    }

    #[test]
    fn nesting_within_the_limit_is_fine() {
        let depth = 30;
        let src = format!(
            "{}test.noop{}",
            "test.func @f() { ".repeat(depth),
            " }".repeat(depth)
        );
        let p = parse(&src);
        assert!(p.is_clean(), "{}", p.diagnostics);
        assert_eq!(p.count(K::Region), depth);
    }

    #[test]
    fn a_program_of_many_ops() {
        let src = "%a = test.const 1 : i32\n".repeat(2_000);
        let p = parse(&src);
        assert!(p.is_clean(), "{}", p.diagnostics);
        assert_eq!(ops(&p).len(), 2_000);
    }
}

mod program {
    use super::*;

    /// The shape of a realistic function: loop, branches, memory, calls, locations.
    const PROGRAM: &str = r#"
#opts = { fast = true, level = 3 : i32 }
!Buf = memref<?xf32>

module @kernels {
  test.func public @dot(%a: !Buf, %b: !Buf {llvm.noalias}, %n: index) -> f32 {
  ^entry:
    %zero = test.const 0 : index
    %acc0 = test.const 0.0 : f32
    test.br ^loop(%zero, %acc0 : index, f32)
  ^loop(%i: index, %acc: f32):
    %cond = test.cmp slt, %i, %n : index
    test.cond_br %cond, ^body(%i, %acc : index, f32), ^exit(%acc : f32)
  ^body(%j: index, %sum: f32):
    %x = test.load %a[%j] : memref<?xf32>
    %y = test.load %b[%j] : memref<?xf32>
    %p = test.binary %x, %y : f32
    %nsum = test.binary %sum, %p : f32
    %one = test.const 1 : index
    %jn = test.binary %j, %one : index
    test.br ^loop(%jn, %nsum : index, f32)
  ^exit(%r: f32):
    test.ret %r : f32
  }

  test.func @scale(%m: !Buf, %f: f32) {
    test.for %k = %lo to %hi step %st {
      %v = test.load %m[%k] : memref<?xf32> loc("scale.dil":12:5)
      %w = test.binary %v, %f : f32
    }
    %r = "d.generic"(%m) <{kind = "x"}> ({ ^bb0(%arg: f32): "d.yield"(%arg) : (f32) -> () }) : (!Buf) -> f32
    %q = test.call @dot(%m, %m, %n) : (!Buf, !Buf, index) -> f32
    test.ret
  }
}
"#;

    #[test]
    fn parses_cleanly() {
        let p = parse_ok(PROGRAM);
        assert_eq!(p.count(K::Region), 5);
        // module body, four labelled blocks of @dot, @scale's body, the loop body, `^bb0`
        assert_eq!(p.count(K::Block), 8);
        assert_eq!(p.count(K::BlockLabel), 5);
        assert_eq!(p.count(K::Successor), 4);
        assert_eq!(p.count(K::Loc), 1);
        assert_lossless(&p);
    }

    #[test]
    fn op_names_in_order() {
        let p = parse_ok(PROGRAM);
        let names: Vec<_> = ops(&p).into_iter().map(|o| op_name(&p, o)).collect();
        assert_eq!(
            &names[..4],
            ["module", "test . func", "test . const", "test . const"]
        );
        assert!(names.contains(&"\"d.generic\"".to_owned()));
        assert!(names.contains(&"\"d.yield\"".to_owned()));
    }

    #[test]
    fn op_names_are_interned_once_per_name() {
        let p = parse_ok(PROGRAM);
        let mut seen = std::collections::HashMap::new();
        for o in ops(&p) {
            let name = op_name(&p, o);
            let id = op_kind(&p, o).name();
            assert_eq!(*seen.entry(name.clone()).or_insert(id), id, "{name}");
        }
    }

    /// Every way of breaking the program leaves a complete tree (the corpus fuzz tests do
    /// the same at character level; this one removes whole lines).
    #[test]
    fn deleting_any_line_terminates_losslessly() {
        let lines: Vec<&str> = PROGRAM.lines().collect();
        for skip in 0..lines.len() {
            let src: String = lines
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != skip)
                .map(|(_, l)| format!("{l}\n"))
                .collect();
            let p = parse(&src);
            assert_lossless(&p);
        }
    }
}
