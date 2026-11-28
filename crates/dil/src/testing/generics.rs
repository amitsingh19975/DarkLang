//! Generic symbols: `!gen.t<0: integer>` / `#gen.v<1>` parameters, `@f<i32, 16>` bindings and `@sym<…>` applications in type
//! position.

use super::*;
use crate::parser::cst::node::NodeKind as K;

mod params {
    use super::*;

    #[test]
    fn a_parameter_is_a_type_written_where_it_is_used() {
        let p = parse_ok("test.gfunc @f(%a: !gen.t<0: integer>, %v: vector<#gen.v<1>x!gen.t<0: integer>>) -> !gen.t<0: integer> { }");
        assert_eq!(p.count(K::ShapeDims), 1);
        let d = p.nodes(K::ShapeDims)[0];
        assert!(p.text(d).starts_with("# gen . v < 1 >"), "{}", p.text(d));
    }

    #[test]
    fn a_header_is_not_part_of_the_syntax_any_more() {
        let p = parse("test.gfunc @f<T: integer>(%a: i32) -> i32 { }\ntest.noop");
        assert!(p.has_error, "{}", p.diagnostics);
        assert_lossless(&p);
    }

    #[test]
    fn a_value_parameter_may_name_its_type() {
        parse_ok("test.gfunc @f(%a: tensor<#gen.v<0: i32>x4xf32>) { }");
    }
}

mod args {
    use super::*;

    #[test]
    fn call_with_bindings() {
        let p = parse_ok("%r = test.gcall @f<i32, 16>(%a) : (i32) -> i32");
        assert_eq!(p.count(K::GenericArgs), 1);
        let a = p.nodes(K::GenericArgs)[0];
        assert_eq!(p.text(a), "< i32 , 16 >");
    }

    #[test]
    fn call_without_bindings() {
        let p = parse_ok("%r = test.gcall @f(%a) : (i32) -> i32");
        assert_eq!(p.count(K::GenericArgs), 0);
    }

    #[test]
    fn args_can_be_types_of_any_shape() {
        parse_ok("%r = test.gcall @f<tensor<4xf32>, (i32) -> i32, !test.pair(a, b)>() : () -> ()");
    }

    #[test]
    fn unclosed_args_recover() {
        let p = parse("%r = test.gcall @f<i32(%a) : (i32) -> i32\ntest.noop");
        assert!(p.has_error);
        assert_lossless(&p);
    }
}

mod symbol_types {
    use super::*;

    #[test]
    fn application_in_type_position() {
        let p = parse_ok("test.gfunc @f(%m: @matrix<i32, 4, 4>) -> @pair<i32> { }");
        assert_eq!(p.count(K::SymbolType), 2);
        assert_eq!(p.count(K::GenericArgs), 2);
    }

    #[test]
    fn without_arguments() {
        let p = parse_ok("test.gfunc @f(%m: @point) { }");
        assert_eq!(p.count(K::SymbolType), 1);
        assert_eq!(p.count(K::GenericArgs), 0);
    }

    #[test]
    fn nested_application() {
        let p = parse_ok("test.gfunc @f(%m: @list<@pair<i32>>) { }");
        assert_eq!(p.count(K::SymbolType), 2);
    }

    #[test]
    fn typedef_with_parameters() {
        parse_ok("test.typedef @matrix = tensor<#gen.v<1>x#gen.v<2>x!gen.t<0>>");
    }

    #[test]
    fn recursive_typedef() {
        parse_ok("test.typedef @list = tuple<!gen.t<0>, @list<!gen.t<0>>>");
    }

    #[test]
    fn in_a_function_type() {
        parse_ok("%r = test.gcall @f(%a) : (@pair<i32>) -> @pair<i64>");
    }

    #[test]
    fn bare_at_is_one_error() {
        let p = parse("test.gfunc @f(%m: @) { }\ntest.noop");
        assert!(p.has_error);
        assert_lossless(&p);
    }
}

mod robustness {
    use super::*;

    #[test]
    fn truncations_terminate_losslessly() {
        let src = "test.gfunc @f(%a: @m<!gen.t<0: integer>, #gen.v<1>>) -> @p<!gen.t<0: integer>> { }\n\
                   %r = test.gcall @f<i32, 16>(%a) : (@p<i32>) -> i32";
        for end in 0..=src.len() {
            if !src.is_char_boundary(end) {
                continue;
            }
            let p = parse(&src[..end]);
            assert_lossless(&p);
        }
    }

    #[test]
    fn deep_nesting_is_bounded() {
        let n = 400;
        let src = format!(
            "test.gfunc @f(%m: {}i32{}) {{ }}",
            "@a<".repeat(n),
            ">".repeat(n)
        );
        let p = parse(&src);
        assert!(p.has_error);
        assert_lossless(&p);
    }
}
