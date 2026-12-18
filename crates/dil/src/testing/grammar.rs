//! Valid input: what the grammar parses to. MLIR syntax.

use super::*;
use crate::parser::cst::node::NodeKind as K;

mod module {
    use super::*;

    #[test]
    fn empty_file_is_an_empty_module() {
        assert_shape("", "(Module)");
    }

    #[test]
    fn stray_semicolons_are_empty_items() {
        let p = parse_ok(";;#a=1;;");
        assert_eq!(p.count(K::AttrAlias), 1);
        assert_eq!(p.count(K::Error), 0);
    }

    #[test]
    fn items_keep_source_order() {
        let p = parse_ok("#a = 1; #b = 2; !c = i32; #d = 3;");
        let names: Vec<_> = p.nodes(K::Name).into_iter().map(|n| p.text(n)).collect();
        // `i32` is the builtin type's own name node
        assert_eq!(names, ["a", "b", "c", "i32", "d"]);
    }

    #[test]
    fn semicolon_is_optional() {
        let p = parse_ok("#a = 1 #b = 2");
        assert_eq!(p.count(K::AttrAlias), 2);
    }
}

mod names {
    use super::*;

    fn name_of(src: &str) -> String {
        let p = parse_ok(src);
        p.text(p.nodes(K::Name)[0])
    }

    #[test]
    fn plain_identifier() {
        assert_eq!(name_of("#abc = 1;"), "abc");
    }

    #[test]
    fn a_type_alias_name_may_be_quoted() {
        assert_eq!(name_of("!\"name with space\" = i32;"), "\"name with space\"");
    }

    #[test]
    fn a_quote_after_a_hash_is_a_raw_string_not_an_alias_name() {
        // `#"…"#` is a raw string, so `#"name"` is no alias name (MLIR has no quoted alias names either)
        let p = parse("#\"name with space\"# = 1;");
        assert!(p.count(K::AttrAlias) == 0 && !p.is_clean(), "{}", p.diagnostics);
    }

    #[test]
    fn dotted_name() {
        assert_eq!(name_of("#a.b.c = 1;"), "a . b . c");
    }

    #[test]
    fn numeric_name() {
        assert_eq!(name_of("#0 = 1;"), "0");
    }
}

mod literals {
    use super::*;

    #[test]
    fn every_literal_kind() {
        for (src, text) in [
            ("#a = 1;", "1"),
            ("#a = 2.5;", "2.5"),
            ("#a = \"s\";", "\"s\""),
            ("#a = 'c';", "'c'"),
            ("#a = true;", "true"),
            ("#a = false;", "false"),
        ] {
            let p = parse_ok(src);
            let lits = p.nodes(K::Literal);
            assert_eq!(lits.len(), 1, "{src}");
            assert_eq!(p.text(lits[0]), text, "{src}");
        }
    }

    #[test]
    fn floats_glued_to_brackets_and_separators_are_floats() {
        // `[1.5` must not lex as `1 . 5`: `dense<[1.0, 2.0]>` is ordinary MLIR
        for src in [
            "#a = [1.5, 2.5];",
            "#a = [0.0];",
            "#a = {k = 2.5,j=3.5};",
            "#a = dense<[1.5, 2.5]> : tensor<2xf32>;",
            "#a = dense<0.5> : tensor<2xf32>;",
            "#a = dense<[[0.0, 1.5], [2.5, 3.5]]> : tensor<2x2xf32>;",
        ] {
            let p = parse_ok(src);
            assert!(p.count(K::Literal) >= 1, "{src}");
        }
    }

    #[test]
    fn dotted_numeric_name_is_not_a_float() {
        // glued to `#` the dot separates path components
        let p = parse_ok("#2.5 = 1;");
        assert_eq!(p.text(p.nodes(K::Name)[0]), "2 . 5");
    }

    #[test]
    fn literal_shape() {
        assert_shape(
            "#a = 1;",
            "(Module (AttrAlias # (Name a) = (AliasValue (AttrValue (Literal 1))) ;))",
        );
    }

    #[test]
    fn typed_literal() {
        assert_shape(
            "#a = 1 : i32;",
            "(Module (AttrAlias # (Name a) = (AliasValue (AttrValue (Literal 1) : \
             (BuiltinType (Name i32)))) ;))",
        );
    }

    #[test]
    fn typed_literals_of_every_kind() {
        for src in [
            "#a = 1 : i7;",
            "#a = 1 : i4096;",
            "#a = 2.5 : f32;",
            "#a = \"s\" : !my.string;",
            "#a = true : i1;",
            "#a = 1 : tensor<2xi8>;",
        ] {
            let p = parse_ok(src);
            assert_eq!(p.count(K::Literal), 1, "{src}");
        }
    }

    #[test]
    fn type_after_colon_is_only_taken_for_literals() {
        // the `:` belongs to the next item: no typed suffix on a dict
        let p = parse("#a = {x = 1} #b = 2");
        assert!(p.is_clean(), "{}", p.diagnostics);
    }

    #[test]
    fn untyped_values_in_dict_entries() {
        let p = parse_ok("#a = {x = 1 : i32, y = 2, z = 3.0 : f64};");
        assert_eq!(p.count(K::Literal), 3);
        assert_eq!(p.count(K::BuiltinType), 2);
    }
}

mod dict {
    use super::*;

    #[test]
    fn empty() {
        assert_shape(
            "#a = {};",
            "(Module (AttrAlias # (Name a) = (AliasValue (AttrValue (AttrDict { }))) ;))",
        );
    }

    #[test]
    fn entries_with_values() {
        let p = parse_ok("#a = {x = 1, y = 2};");
        assert_eq!(p.count(K::AttrEntry), 2);
        let keys: Vec<_> = p.nodes(K::AttrKey).into_iter().map(|n| p.text(n)).collect();
        assert_eq!(keys, ["x", "y"]);
    }

    #[test]
    fn unit_entry_has_no_value() {
        let p = parse_ok("#a = {flag, x = 1};");
        let entries = p.nodes(K::AttrEntry);
        assert_eq!(entries.len(), 2);
        assert_eq!(p.child_kinds(entries[0]), [K::AttrKey]);
        assert_eq!(p.child_kinds(entries[1]), [K::AttrKey, K::AttrValue]);
    }

    #[test]
    fn string_key_and_trailing_comma() {
        let p = parse_ok("#a = {\"two words\" = 2,};");
        assert_eq!(p.text(p.nodes(K::AttrKey)[0]), "\"two words\"");
    }

    #[test]
    fn dotted_keys() {
        let p = parse_ok("#a = {llvm.noinline, my.key = 1};");
        let keys: Vec<_> = p.nodes(K::AttrKey).into_iter().map(|n| p.text(n)).collect();
        assert_eq!(keys, ["llvm . noinline", "my . key"]);
    }

    #[test]
    fn nested() {
        let p = parse_ok("#a = {x = {y = [1, {z = 2}]}};");
        assert_eq!(p.count(K::AttrDict), 3);
        assert_eq!(p.count(K::AttrList), 1);
    }
}

mod list {
    use super::*;

    #[test]
    fn empty() {
        assert_shape(
            "#a = [];",
            "(Module (AttrAlias # (Name a) = (AliasValue (AttrValue (AttrList [ ]))) ;))",
        );
    }

    #[test]
    fn elements() {
        let p = parse_ok("#a = [1, \"two\", true];");
        assert_eq!(p.count(K::Literal), 3);
    }

    #[test]
    fn trailing_comma_and_nesting() {
        let p = parse_ok("#a = [[1], [2,],];");
        assert_eq!(p.count(K::AttrList), 3);
    }

    #[test]
    fn mixed_attribute_kinds() {
        let p = parse_ok("#x = 1; #a = [1 : i8, i32, !d.t, @f, #x, {k = 1}];");
        assert_eq!(p.count(K::AttrRef), 1);
        assert_eq!(p.count(K::SymboldRef), 1);
        assert_eq!(p.count(K::BuiltinType), 2);
        assert_eq!(p.count(K::Type), 1);
    }
}

mod references {
    use super::*;

    #[test]
    fn reference_to_earlier_alias() {
        let p = parse_ok("#a = 1; #b = #a;");
        assert_eq!(p.count(K::AttrRef), 1);
    }

    #[test]
    fn the_hash_is_required_for_a_reference() {
        // bare `a` is a builtin type named `a`, not the alias
        let p = parse_ok("#a = 1; #b = a;");
        assert_eq!(p.count(K::AttrRef), 0);
        assert_eq!(p.count(K::BuiltinType), 1);
    }

    #[test]
    fn reference_to_unknown_name_is_not_a_ref() {
        // aliases must be declared before use; the unresolved name stays a plain value
        let p = parse_ok("#b = #a;");
        assert_eq!(p.count(K::AttrRef), 0);
    }

    #[test]
    fn reference_inside_containers() {
        let p = parse_ok("#a = 1; #b = [#a, {k = #a}];");
        assert_eq!(p.count(K::AttrRef), 2);
    }

    #[test]
    fn attribute_namespace_is_separate_from_types() {
        let p = parse_ok("#x = 1; #y = !x;");
        assert_eq!(p.count(K::TypeRef), 0);
        assert_eq!(p.count(K::AttrRef), 0);
    }
}

mod builtin_types {
    use super::*;

    fn builtin(src: &str) -> String {
        let p = parse_ok(&format!("!t = {src};"));
        assert_eq!(p.count(K::BuiltinType), 1, "{src}");
        p.text(p.nodes(K::BuiltinType)[0])
    }

    #[test]
    fn scalars() {
        for name in [
            "i1", "i8", "i32", "i64", "i128", "f16", "bf16", "f32", "f64", "f80", "f128", "index",
            "none",
        ] {
            assert_eq!(builtin(name), name);
        }
    }

    #[test]
    fn integer_width_is_arbitrary() {
        // the CST keeps the spelling; whether `i4096` is supported is not its business
        for name in ["i7", "i13", "i24", "i1000", "i4096", "i1234567890123"] {
            assert_eq!(builtin(name), name);
        }
    }

    #[test]
    fn scalar_shape() {
        assert_shape(
            "!t = i32;",
            "(Module (TypeAlias ! (Name t) = (AliasValue (BuiltinType (Name i32))) ;))",
        );
    }
}

mod shaped_types {
    use super::*;

    /// Source text of the `ShapeDims` node inside the first builtin type.
    fn dims(src: &str) -> String {
        let p = parse_ok(&format!("!t = {src};"));
        let d = p.nodes(K::ShapeDims);
        assert_eq!(d.len(), 1, "{src}");
        p.text(d[0])
    }

    #[test]
    fn static_dimensions() {
        // the lexer splits `4x8xf32` into `4`, `x8xf32`; both stay in one node
        assert_eq!(dims("tensor<4x8xf32>"), "4 x8xf32");
        assert_eq!(dims("vector<4xf32>"), "4 xf32");
        assert_eq!(dims("memref<2x3x4xi8>"), "2 x3x4xi8");
    }

    #[test]
    fn dynamic_dimensions() {
        assert_eq!(dims("tensor<4x?xf32>"), "4 x ? xf32");
        assert_eq!(dims("tensor<?x4xf32>"), "? x4xf32");
        assert_eq!(dims("tensor<?x?xf32>"), "? x ? xf32");
    }

    #[test]
    fn unranked() {
        assert_eq!(dims("tensor<*xf32>"), "* xf32");
        assert_eq!(dims("memref<*xi32>"), "* xi32");
    }

    #[test]
    fn scalable_dimensions() {
        // `[4]` is a scalable dimension; the brackets stay glued into the run
        assert_eq!(dims("vector<[4]xf32>"), "[ 4 ] xf32");
        assert_eq!(dims("vector<2x[4]xf32>"), "2 x [ 4 ] xf32");
        assert_eq!(dims("vector<[2]x[4]xi8>"), "[ 2 ] x [ 4 ] xi8");
        assert_eq!(dims("vector<4x[8]x2xf32>"), "4 x [ 8 ] x2xf32");
    }

    #[test]
    fn scalable_dimension_with_a_list_after_it_is_not_confused() {
        // the second element is an attribute list, not part of the dimensions
        let p = parse_ok("!t = memref<[4]xf32, [1, 2]>;");
        assert_eq!(p.count(K::AttrList), 1);
        assert_eq!(p.count(K::ShapeDims), 1);
    }

    #[test]
    fn element_type_only() {
        let p = parse_ok("!t = tensor<f32>;");
        assert_eq!(p.count(K::ShapeDims), 0);
        assert_eq!(p.count(K::BuiltinType), 2); // tensor, f32
    }

    #[test]
    fn arbitrary_width_integer_elements() {
        assert_eq!(dims("tensor<8xi4096>"), "8 xi4096");
        assert_eq!(dims("tensor<2x2xi7>"), "2 x2xi7");
    }

    #[test]
    fn element_type_with_parameters() {
        // `x4xvector` is one token: the element type starts inside it and `<…>` follows
        let p = parse_ok("!t = tensor<4x4xvector<4xf32>>;");
        assert_eq!(p.count(K::ShapeDims), 2);
        assert_eq!(p.count(K::TypeParams), 2);
    }

    #[test]
    fn dialect_element_types_end_the_dimension_run() {
        // `4x` then `!d.t`: the dialect type is the element type, inside the `ShapeDims` node
        let p = parse_ok("!t = tensor<4x!d.t>;");
        assert_eq!(p.count(K::ShapeDims), 1);
        assert_eq!(p.count(K::Type), 1);
        parse_ok("!t = tensor<2x3x!d.t<1, 2>>;");
        parse_ok("!t = vector<[4]x!d.t>;");
    }

    #[test]
    fn dialect_element_type_must_be_glued_to_the_dimensions() {
        // a space before `!` is not part of the run
        let p = parse("!t = tensor<4x !d.t>;");
        assert!(p.has_error);
    }

    #[test]
    fn trailing_layout_and_memory_space() {
        let p = parse_ok("#l = 1; !t = memref<4x4xf32, #l, 1>;");
        assert_eq!(p.count(K::AttrRef), 1);
        assert_eq!(p.count(K::TypeParams), 1);
    }

    #[test]
    fn complex_and_tuple_take_types() {
        let p = parse_ok("!c = complex<f32>; !t = tuple<i32, f32, tensor<2xi8>>;");
        assert_eq!(p.count(K::ShapeDims), 1);
        assert_eq!(p.count(K::TypeParams), 3);
        let p = parse_ok("!t = tuple<>;");
        assert_eq!(p.count(K::TypeParams), 1);
    }

    #[test]
    fn whitespace_inside_a_dimension_list_ends_it() {
        // MLIR does not allow `4 x 8 x f32`; the run stops at whitespace
        let p = parse("!t = tensor<4 x8xf32>;");
        assert!(p.has_error || !p.diagnostics.is_empty());
    }

    #[test]
    fn shape_tree() {
        assert_shape(
            "!t = tensor<4x?xf32>;",
            "(Module (TypeAlias ! (Name t) = (AliasValue (BuiltinType (Name tensor) \
             (TypeParams < (ShapeDims 4 x ? xf32) >))) ;))",
        );
    }
}

mod function_types {
    use super::*;

    #[test]
    fn single_result() {
        assert_shape(
            "!f = (i32, f32) -> i64;",
            "(Module (TypeAlias ! (Name f) = (AliasValue (FuncType \
             (ExprList ( (BuiltinType (Name i32)) , (BuiltinType (Name f32)) )) -> \
             (BuiltinType (Name i64)))) ;))",
        );
    }

    #[test]
    fn result_list_and_empty_lists() {
        let p = parse_ok("!f = (i32) -> (i32, f32); !g = () -> (); !h = () -> i1;");
        assert_eq!(p.count(K::FuncType), 3);
    }

    #[test]
    fn nested_function_types() {
        let p = parse_ok("!f = ((i32) -> i32) -> ((i32) -> i32);");
        assert_eq!(p.count(K::FuncType), 3);
    }

    #[test]
    fn as_an_attribute_and_in_a_dict() {
        let p = parse_ok("#a = {type = (i32) -> i32};");
        assert_eq!(p.count(K::FuncType), 1);
    }
}

mod dialect_types {
    use super::*;

    #[test]
    fn simple() {
        assert_shape(
            "!Elem = !my.f32;",
            "(Module (TypeAlias ! (Name Elem) = (AliasValue (Type ! (Name my . f32))) ;))",
        );
    }

    #[test]
    fn with_generic_parameters() {
        let p = parse_ok("!g = !type.generic<\"T\", 0>;");
        assert_eq!(p.count(K::AttrDialect), 1);
        assert_eq!(p.count(K::Literal), 2);
        assert_eq!(p.count(K::Type), 1);
    }

    #[test]
    fn parameters_may_be_any_attribute() {
        let p = parse_ok("#x = 1; !g = !d.t<i32, #x, {a = 1}, [1, 2], @f, !d.u>;");
        assert_eq!(p.count(K::AttrRef), 1);
        assert_eq!(p.count(K::Type), 2);
    }

    #[test]
    fn reference_to_earlier_type_alias() {
        let p = parse_ok("!a = i32; !b = !a;");
        assert_eq!(p.count(K::TypeRef), 1);
        assert_eq!(p.count(K::Type), 0);
    }

    #[test]
    fn unknown_alias_is_a_plain_dialect_type() {
        let p = parse_ok("!b = !a;");
        assert_eq!(p.count(K::TypeRef), 0);
        assert_eq!(p.count(K::Type), 1);
    }

    #[test]
    fn alias_may_refer_to_itself_for_recursive_types() {
        let p = parse_ok("!node = !node;");
        assert_eq!(p.count(K::TypeRef), 1);
    }

    #[test]
    fn alias_usable_inside_other_types_and_attributes() {
        let p = parse_ok("!t = i32; #a = [!t, {ty = !t}]; !f = (!t) -> !t;");
        assert_eq!(p.count(K::TypeRef), 4);
    }

    #[test]
    fn type_alias_to_any_type() {
        let p = parse_ok("!a = i32; !b = tensor<2xf32>; !c = (i32) -> i32; !d = !x.y;");
        assert_eq!(p.count(K::TypeAlias), 4);
    }
}

mod symbols {
    use super::*;

    #[test]
    fn simple() {
        assert_shape(
            "#a = @main;",
            "(Module (AttrAlias # (Name a) = (AliasValue (SymboldRef @ (Name main))) ;))",
        );
    }

    #[test]
    fn nested_path_repeats_the_at_sign() {
        let p = parse_ok("#a = @outer::@inner::@leaf;");
        let names: Vec<_> = p
            .nodes(K::Name)
            .into_iter()
            .skip(1)
            .map(|n| p.text(n))
            .collect();
        assert_eq!(names, ["outer", "inner", "leaf"]);
        assert_eq!(p.count(K::SymboldRef), 1);
    }

    #[test]
    fn quoted_names() {
        let p = parse_ok("#a = @\"my fn\"; #b = @\"ns\"::@\"leaf fn\";");
        assert_eq!(p.count(K::SymboldRef), 2);
    }

    #[test]
    fn inside_containers() {
        let p = parse_ok("#a = [@f, {callee = @g::@h}];");
        assert_eq!(p.count(K::SymboldRef), 2);
    }

    #[test]
    fn there_are_no_symbol_aliases() {
        // MLIR has none: a top-level `@name = ...` is not an item
        let p = parse("@main = @other;");
        assert!(p.has_error);
        assert_eq!(p.count(K::AttrAlias), 0);
    }
}

mod builtin_attributes {
    use super::*;

    #[test]
    fn unit() {
        let p = parse_ok("#a = unit; #b = {flag = unit};");
        assert_eq!(
            p.count(K::BuiltinType),
            0,
            "`unit` is an attribute, not a type"
        );
    }

    #[test]
    fn dense_with_a_type() {
        let p = parse_ok("#a = dense<[1, 2, 3]> : tensor<3xi32>;");
        assert_eq!(p.count(K::AttrDialect), 1);
        assert_eq!(p.count(K::ShapeDims), 1);
        assert_eq!(p.count(K::Literal), 3);
    }

    #[test]
    fn dense_splat_and_nested() {
        let p = parse_ok(
            "#a = dense<0> : tensor<4xi8>; #b = dense<[[1, 2], [3, 4]]> : tensor<2x2xi32>;",
        );
        assert_eq!(p.count(K::AttrDialect), 2);
    }

    #[test]
    fn sparse_and_dense_resource() {
        let p = parse_ok(
            "#a = sparse<[[0, 0]], [1]> : tensor<2x2xi8>; #b = dense_resource<\"blob\"> : tensor<4xf32>;",
        );
        assert_eq!(p.count(K::AttrDialect), 2);
    }

    #[test]
    fn the_compact_array_attribute_is_an_element_type_and_elements() {
        // MLIR's `array<i32: 1, 2>`: the element type, then the elements.
        let p = parse_ok("#a = array<i32: 1, 2>; #b = [1, 2]; #c = dense<[1, 2]> : tensor<2xi64>;");
        // builtin types: `i32` (the array's) and `tensor`
        assert_eq!(p.count(K::BuiltinType), 2);
    }

    #[test]
    fn a_type_is_an_attribute() {
        let p = parse_ok("#a = {type = i32, other = !d.t, shaped = tensor<2xf32>};");
        assert_eq!(p.count(K::BuiltinType), 2); // `i32` and `tensor`; `2xf32` is a ShapeDims
        assert_eq!(p.count(K::Type), 1);
    }
}

/// Types and attributes handed to a dialect's own CST parser (see `testing/dialect.rs`).
mod dialect_syntax {
    use super::*;

    #[test]
    fn dialect_parses_its_own_type_syntax() {
        let p = parse_ok("!t = !test.pair(a, b);");
        assert_eq!(p.count(K::TypeAlias), 1);
        assert_eq!(p.count(K::Type), 1);
        assert_eq!(p.count(K::AttrDialect), 1);
        let names: Vec<_> = p.nodes(K::Name).into_iter().map(|n| p.text(n)).collect();
        assert_eq!(names, ["t", "test . pair", "a", "b"]);
        assert_eq!(p.count(K::Error), 0);
    }

    #[test]
    fn dialect_type_inside_attribute_values() {
        let p = parse_ok("#a = [!test.pair(x, y), {ty = !test.pair(z)}];");
        assert_eq!(p.count(K::Type), 2);
        assert_eq!(p.count(K::AttrDialect), 2);
    }

    #[test]
    fn dialect_parses_its_own_attribute_syntax() {
        let p = parse_ok("#a = #test.attr(1, 2);");
        assert_eq!(p.count(K::AttrDialect), 1);
        assert_eq!(p.count(K::Literal), 2);
    }

    #[test]
    fn dialect_attribute_needs_the_hash() {
        // bare `test.attr` is a builtin type named `test`, followed by junk
        let p = parse("#a = test.attr(1, 2);");
        assert!(p.has_error);
    }

    #[test]
    fn dialect_parser_is_context_specific() {
        // `test.pair` only handles types: in attribute position it declines, so the plain
        // name parses with the generic rule, and `test.attr` declines in type position
        let p = parse_ok("#a = #test.pair;");
        assert_eq!(p.count(K::AttrDialect), 0);
        let p = parse_ok("!t = !test.attr<1>;");
        assert_eq!(p.count(K::AttrDialect), 1); // generic `<...>` params
    }

    #[test]
    fn declining_falls_back_to_generic_params() {
        let p = parse_ok("!t = !test.skip<1, \"x\">;");
        assert_eq!(p.count(K::AttrDialect), 1);
        assert_eq!(p.count(K::Literal), 2);
    }

    #[test]
    fn unknown_dialect_uses_generic_params() {
        let p = parse_ok("!t = !other.thing<1, 2>; #a = #other.attr<3>;");
        assert_eq!(p.count(K::AttrDialect), 2);
    }

    #[test]
    fn dialect_result_is_not_an_alias_reference() {
        let p = parse_ok("!t = !test.pair(a); !u = !t;");
        assert_eq!(p.count(K::TypeRef), 1); // only `!t`
        assert_eq!(p.count(K::Type), 1);
    }

    /// Like MLIR, a declared alias wins over a dialect type of the same name. Pinned so
    /// changing it is a deliberate decision.
    #[test]
    fn type_alias_wins_over_a_same_named_dialect_type() {
        // `!test.pair` is an alias here, so the use is a `TypeRef`, not the dialect's type
        let p = parse_ok("!test.pair = i32; !u = !test.pair;");
        assert_eq!(p.count(K::TypeRef), 1);
        assert_eq!(p.count(K::AttrDialect), 0);

        // the dialect's own `(a)` body is then left over: an error, as in MLIR
        let p = parse("!test.pair = i32; !u = !test.pair(a);");
        assert!(p.has_error, "{}", p.diagnostics);
        assert_eq!(p.count(K::TypeRef), 1);
    }

    #[test]
    fn attribute_alias_wins_over_a_same_named_dialect_attribute() {
        let p = parse_ok("#test.attr = 1; #u = #test.attr;");
        assert_eq!(p.count(K::AttrRef), 1);
        assert_eq!(p.count(K::AttrDialect), 0);

        let p = parse("#test.attr = 1; #u = #test.attr(1, 2);");
        assert!(p.has_error, "{}", p.diagnostics);
    }

    #[test]
    fn dialect_wins_until_the_alias_is_declared() {
        // order is textual: before the alias exists the dialect parses its own syntax
        let p = parse_ok("!u = !test.pair(a); !test.pair = i32;");
        assert_eq!(p.count(K::TypeRef), 0);
        assert_eq!(p.count(K::AttrDialect), 1);
    }

    #[test]
    fn alias_with_a_parameter_list_is_a_dialect_type() {
        // `!name<…>` is never an alias reference: aliases have no parameters
        let p = parse_ok("!list = i32; !u = !list<1, 2>;");
        assert_eq!(p.count(K::TypeRef), 0);
        assert_eq!(p.count(K::Type), 1);
    }

    #[test]
    fn aliases_still_resolve_when_no_dialect_claims_the_name() {
        let p = parse_ok("!mine = i32; !u = !mine;");
        assert_eq!(p.count(K::TypeRef), 1);
    }
}

mod tokens {
    use super::*;

    /// The tree is lossless: every token appears exactly once, in order.
    #[test]
    fn tree_covers_every_token_in_order() {
        let p = parse_ok(
            "#a = {x = [1 : i8, 2], y};\n#b = #a;\n!t = tensor<4x?xf32, #a>;\n!f = (i32) -> i32;\n#s = @a::@b;\n",
        );
        assert_lossless(&p);
    }

    #[test]
    fn node_token_spans_nest() {
        let p = parse_ok("#a = [1, 2];");
        let alias = p.nodes(K::AttrAlias)[0];
        let list = p.nodes(K::AttrList)[0];
        let a = p.cst.node(alias).token;
        let l = p.cst.node(list).token;
        assert!(a.start_index().value() <= l.start_index().value());
        assert!(l.end_index().value() <= a.end_index().value());
    }
}

mod nesting_limit {
    use super::*;

    #[test]
    fn deeply_nested_values_do_not_overflow_the_stack() {
        for depth in [600, 5_000, 50_000] {
            for src in [
                format!("#a = {}1{};", "[".repeat(depth), "]".repeat(depth)),
                format!("#a = {}1{};", "{k = ".repeat(depth), "}".repeat(depth)),
                format!("!a = {}i32{};", "tensor<".repeat(depth), ">".repeat(depth)),
                format!("!a = {}i32{};", "(".repeat(depth), ") -> i32".repeat(depth)),
                format!("!a = {}i32;", "!d.t<".repeat(depth)),
            ] {
                let p = parse(&src);
                assert!(p.has_error || !p.diagnostics.is_empty(), "depth {depth}");
                assert_lossless(&p);
            }
        }
    }

    #[test]
    fn nesting_within_the_limit_is_fine() {
        let p = parse(&format!("#a = {}1{};", "[".repeat(100), "]".repeat(100)));
        assert!(p.is_clean(), "{}", p.diagnostics);
        let p = parse(&format!(
            "!a = {}i32{};",
            "tensor<".repeat(40),
            ">".repeat(40)
        ));
        assert!(p.is_clean(), "{}", p.diagnostics);
    }
}
