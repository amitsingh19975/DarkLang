//! Generic symbols: `<T: integer, N: index>` headers, `@f<i32, 16>` bindings and `@sym<…>`
//! applications in type position.

use super::*;
use crate::parser::cst::node::NodeKind as K;

mod header {
    use super::*;

    #[test]
    fn function_header() {
        let p = parse_ok("test.gfunc @f<T: integer, N: index>(%a: i32) -> i32 { }");
        assert_eq!(p.count(K::GenericHeader), 1);
        assert_eq!(p.count(K::GenericParam), 2);
        let h = p.nodes(K::GenericHeader)[0];
        assert_eq!(p.text(h), "< T : integer , N : index >");
    }

    #[test]
    fn no_header_is_still_fine() {
        let p = parse_ok("test.gfunc @f(%a: i32) -> i32 { }");
        assert_eq!(p.count(K::GenericHeader), 0);
    }

    #[test]
    fn empty_header_and_trailing_comma() {
        parse_ok("test.gfunc @f<>() { }");
        parse_ok("test.gfunc @f<T: type,>() { }");
    }

    #[test]
    fn constraint_is_a_type() {
        let p = parse_ok("test.gfunc @f<T: tensor<4xf32>>() { }");
        assert_eq!(p.count(K::GenericParam), 1);
    }

    #[test]
    fn a_parameter_without_a_constraint_is_universal_not_an_error() {
        let p = parse("test.gfunc @f<T>() { }\ntest.noop");
        assert!(!p.has_error, "{}", p.diagnostics);
        assert_lossless(&p);
    }

    #[test]
    fn bad_name_is_one_error() {
        let p = parse("test.gfunc @f<1: type>() { }\ntest.noop");
        assert_eq!(p.error_count(), 1, "{}", p.diagnostics);
        assert_lossless(&p);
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
    fn typedef_with_header() {
        let p = parse_ok("test.typedef @matrix<T: type, M: index, N: index> = tensor<4x4xf32>");
        assert_eq!(p.count(K::GenericParam), 3);
    }

    #[test]
    fn recursive_typedef() {
        parse_ok("test.typedef @list<T: type> = tuple<T, @list<T>>");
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
        let src = "test.gfunc @f<T: integer, N: index>(%a: @m<T, N>) -> @p<T> { }\n\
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
