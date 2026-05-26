/// Layer 3: Structural tests — assert directly on IR node structure.
/// These are precise and refactor-safe: no string matching.
use dark_lang_dil::{
    parser::ir::{
        attr::{IrAttrKey, IrAttrValue},
        types::IrType,
    },
    testing::compile,
};

// == helpers

fn func_count(src: &str) -> usize {
    let r = compile(src).unwrap();
    // exclude synthetic <module_body> if present
    r.module
        .functions
        .iter()
        .filter(|f| r.module.get_ident(f.name) != "<module_body>")
        .count()
}

// == function structure

#[test]
fn func_param_count() {
    let r = compile(
        r#"
        func.def @add(%a : !i32, %b : !i32) -> !i32 {
            ^entry: ctrl.ret %a : !i32;
        }
        "#,
    )
    .unwrap();
    let module = &r.module;
    let func = module
        .functions
        .iter()
        .find(|f| {
            let name = module.get_ident(f.name);
            name == "add"
        })
        .expect("func @add not found");
    assert_eq!(func.params.len(), 2, "expected 2 params");
}

#[test]
fn func_return_type_i32() {
    let r = compile(
        r#"
        func.def @f(%x : !i32) -> !i32 {
            ^entry: ctrl.ret %x : !i32;
        }
        "#,
    )
    .unwrap();
    let module = &r.module;
    let func = module
        .functions
        .iter()
        .find(|f| module.get_ident(f.name) == "f")
        .unwrap();
    assert_eq!(func.ret_ty.len(), 1);
    let ty = r.ctx.get_type(func.ret_ty[0]).cloned();
    assert!(
        matches!(ty, Some(IrType::Integer(32))),
        "expected !i32 return"
    );
}

#[test]
fn multiple_funcs_registered() {
    assert_eq!(
        func_count(
            r#"
        func.def @f1(%a : !i32) -> !i32 {
            ^entry: ctrl.ret %a : !i32;
        }
        func.def @f2(%a : !i32) -> !i32 {
            ^entry: ctrl.ret %a : !i32;
        }
        func.def @f3(%a : !i32) -> !i32 {
            ^entry: ctrl.ret %a : !i32;
        }
    "#
        ),
        3
    );
}

// == ops

#[test]
fn module_body_op_count() {
    let r = compile(
        r#"
        %c0 = arith.const 0 : !i32;
        %c1 = arith.const 1 : !i32;
        %c2 = arith.const 2 : !i32;
        "#,
    )
    .unwrap();
    let module = &r.module;
    let body = module
        .functions
        .iter()
        .find(|f| module.get_ident(f.name) == "<module_body>")
        .expect("module_body not found");
    let total_ops: usize = body.body.blocks.iter().map(|b| b.ops.len()).sum();
    assert_eq!(total_ops, 3, "expected 3 arith.const ops");
}

// == types

#[test]
fn integer_type_widths() {
    let r = compile(
        r#"
        func.def @f(%a : !i8, %b : !i16, %c : !i32, %d : !i64) {
            ^entry: ctrl.ret;
        }
        "#,
    )
    .unwrap();
    let module = &r.module;
    let func = module
        .functions
        .iter()
        .find(|f| module.get_ident(f.name) == "f")
        .unwrap();
    let widths: Vec<u32> = func
        .params
        .iter()
        .map(|p| match r.ctx.get_type(p.ty).cloned() {
            Some(IrType::Integer(w)) => w,
            t => panic!("expected Integer, got {:?}", t),
        })
        .collect();
    assert_eq!(widths, [8, 16, 32, 64]);
}

#[test]
fn memref_dim_count() {
    let r = compile(
        r#"
        func.def @f(%A : !memref<!i32, ?, ?, ?>) {
            ^entry: ctrl.ret;
        }
        "#,
    )
    .unwrap();
    let module = &r.module;
    let func = module
        .functions
        .iter()
        .find(|f| module.get_ident(f.name) == "f")
        .unwrap();
    let param_ty = r.ctx.get_type(func.params[0].ty).cloned();
    match param_ty {
        Some(IrType::Memref(_, dims, _)) => {
            assert_eq!(dims.len(), 3, "expected 3 dynamic dims");
        }
        t => panic!("expected Memref, got {:?}", t),
    }
}

// == aliases

#[test]
fn string_alias_stored() {
    let r = compile(r#"#greeting = "hello";"#).unwrap();
    let alias = r
        .module
        .aliases
        .iter()
        .find(|a| r.module.get_ident(a.name) == "greeting")
        .expect("alias #greeting not found");
    use dark_lang_dil::parser::ir::module::IrAliasValue;
    assert!(matches!(
        &alias.value,
        IrAliasValue::AttrValue(IrAttrValue::Str(_))
    ));
}

#[test]
fn attr_alias_count() {
    let r = compile(
        r#"
        #a = #affine.map(d0) -> d0;
        #b = #affine.map(d0, d1) -> d0;
        #c = "text";
        "#,
    )
    .unwrap();
    assert_eq!(r.module.aliases.len(), 3);
}
