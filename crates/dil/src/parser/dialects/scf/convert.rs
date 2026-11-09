//! IR for the `scf` ops, and the check that what is yielded is what the op produces.

use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, ResultArityMismatch, ResultTypeMismatch, UnexpectedOperandCount,
    YieldArityMismatch, YieldTypeMismatch,
};

use crate::parser::{
    convert::dialect::{CheckCx, ConvertResult, FinishCx, IrConverter, OpConv},
    cst::{NodeId, node::NodeKind},
    ir::{
        ids::{OpId, TypeId},
        op::RegionKind,
        types::Type,
    },
};

use super::ScfDialect;

impl IrConverter for ScfDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match name {
            "scf.for" => for_op(cx),
            "scf.while" => while_op(cx),
            "scf.condition" => condition(cx),
            "scf.yield" | "scf.reduce.return" => yield_op(cx),
            "scf.execute_region" => execute_region(cx),
            "scf.index_switch" => index_switch(cx),
            "scf.parallel" => parallel(cx),
            "scf.forall" => forall(cx),
            "scf.forall.in_parallel" => {
                if let Some(region) = cx.find(NodeKind::Region) {
                    let r = cx.region(region);
                    cx.ensure_terminator(r, "scf.yield");
                }
                cx.results(&[]);
            }
            "scf.reduce" => reduce(cx),
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }

    fn finish(&self, cx: &mut FinishCx<'_, '_>) {
        cx.par_check(check_yields);
    }

    fn check(&self, cx: &mut CheckCx<'_>, ops: &[OpId]) {
        check_yields(cx, ops);
    }
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(
        kind,
        NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType
    )
}

/// The `-> types` of the op: an `ExprList` or one type, directly under the op node.
fn result_types(cx: &mut OpConv) -> Vec<TypeId> {
    for node in cx.nodes() {
        let kind = cx.kind(node);
        if kind == NodeKind::ExprList || is_type_node(kind) {
            return cx.types(node);
        }
    }
    Vec::new()
}

fn value_use_children(cx: &OpConv, node: NodeId) -> Vec<NodeId> {
    cx.children(node)
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
        .collect()
}

fn var_name(cx: &OpConv, def: NodeId) -> String {
    cx.tokens_of(def)
        .iter()
        .skip(1)
        .map(|&t| cx.token_text(t))
        .collect()
}

/// `(%a = %init, …)` -> names and init nodes.
fn bindings(cx: &OpConv) -> Vec<(String, Option<NodeId>)> {
    let Some(list) = cx.find(NodeKind::ParamList) else {
        return Vec::new();
    };
    cx.children(list)
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ParamItem)
        .map(|item| {
            let name = cx
                .find_in(item, NodeKind::ValueDef)
                .map(|d| var_name(cx, d))
                .unwrap_or_default();
            (name, cx.find_in(item, NodeKind::ValueUse))
        })
        .collect()
}

/// `scf.for %i = %lb to %ub step %s [: T] [iter_args(%a = %x) -> (U)] { … }`
fn for_op(cx: &mut OpConv) {
    let iv_ty = cx
        .colon_type()
        .unwrap_or_else(|| cx.intern_type(Type::Index));
    if !matches!(
        cx.type_of(iv_ty),
        Some(Type::Integer(_) | Type::Signed(_) | Type::Unsigned(_)) | Some(Type::Index)
    ) {
        let (at, found) = (cx.at(), cx.type_string(iv_ty));
        cx.error(
            at,
            OperandTypeMismatch::diag("the operand", "scf.for", "an integer type", &found),
        );
    }
    let iv_name = cx
        .find(NodeKind::ValueDef)
        .map(|d| var_name(cx, d))
        .unwrap_or_default();

    // lower bound, upper bound, step
    let bounds = value_use_children(cx, cx.node());
    for u in bounds {
        cx.operand(u, Some(iv_ty));
    }
    let count = cx
        .nodes()
        .iter()
        .filter(|&&n| cx.kind(n) == NodeKind::ValueUse)
        .count();
    if count != 3 {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag("scf.for bounds", "3", count),
        );
    }

    // loop-carried values
    let declared = result_types(cx);
    let mut entry: Vec<(String, TypeId)> = vec![(iv_name, iv_ty)];
    let mut carried = Vec::new();
    for (i, (name, init)) in bindings(cx).into_iter().enumerate() {
        let ty = match init {
            Some(init) => {
                let v = cx.operand(init, declared.get(i).copied());
                cx.value_ty(v)
            }
            None => TypeId::POISON,
        };
        entry.push((name, ty));
        carried.push(ty);
    }
    let types = if declared.is_empty() {
        carried.clone()
    } else {
        declared.clone()
    };
    if !declared.is_empty() || !carried.is_empty() {
        if declared.len() != carried.len() {
            let at = cx.at();
            cx.error(
                at,
                ResultArityMismatch::diag("scf.for", declared.len(), carried.len()),
            );
        } else {
            for (i, (d, c)) in declared.iter().zip(&carried).enumerate() {
                if d != c {
                    let (at, found, expected) = (cx.at(), cx.type_string(*d), cx.type_string(*c));
                    cx.error(
                        at,
                        ResultTypeMismatch::diag(i, "scf.for", &found, &expected),
                    );
                }
            }
        }
    }

    if let Some(region) = cx.find(NodeKind::Region) {
        let r = cx.region_with(region, RegionKind::SsaCfg, &entry);
        cx.ensure_terminator(r, "scf.yield");
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.results(&types);
}

/// `scf.while (%a = %x) : (T) -> U { before } do { after }`
fn while_op(cx: &mut OpConv) {
    let sig = cx
        .find(NodeKind::TypeSign)
        .and_then(|s| cx.children(s).first().copied())
        .map(|f| cx.ty(f))
        .and_then(|t| cx.type_of(t));
    let Some(Type::Func(sig)) = sig else {
        let at = cx.at();
        cx.unsupported(at, "scf.while without a function type");
        return;
    };

    let binds = bindings(cx);
    if binds.len() != sig.inputs.len() {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag("scf.while", &sig.inputs.len().to_string(), binds.len()),
        );
    }
    let mut entry = Vec::new();
    for (i, (name, init)) in binds.into_iter().enumerate() {
        let want = sig.inputs.get(i).copied();
        if let Some(init) = init {
            cx.operand(init, want);
        }
        entry.push((name, want.unwrap_or(TypeId::POISON)));
    }

    let regions = cx.find_all(NodeKind::Region);
    if let Some(&before) = regions.first() {
        cx.region_with(before, RegionKind::SsaCfg, &entry);
    }
    if let Some(&after) = regions.get(1) {
        let r = cx.region(after);
        cx.ensure_terminator(r, "scf.yield");
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.results(&sig.outputs);
}

/// `scf.condition(%c) %a, %b : T, U`
fn condition(cx: &mut OpConv) {
    let tys = cx.colon_types();
    let i1 = cx.intern_type(Type::Integer(1));
    let mut uses = value_use_children(cx, cx.node());
    if let Some(list) = cx.find(NodeKind::OperandList) {
        uses.extend(value_use_children(cx, list));
    }
    for (i, u) in uses.into_iter().enumerate() {
        if i == 0 {
            cx.operand(u, Some(i1));
        } else {
            cx.operand(u, tys.get(i - 1).copied());
        }
    }
}

/// `scf.yield %a, %b : T, U`
fn yield_op(cx: &mut OpConv) {
    let tys = cx.colon_types();
    if let Some(list) = cx.find(NodeKind::OperandList) {
        for (i, u) in value_use_children(cx, list).into_iter().enumerate() {
            cx.operand(u, tys.get(i).copied());
        }
    }
}

/// The names in a `(%i, %j)` list of induction variables.
fn induction_names(cx: &OpConv) -> Vec<String> {
    let Some(list) = cx.find(NodeKind::ParamList) else {
        return Vec::new();
    };
    cx.children(list)
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ValueDef)
        .map(|d| var_name(cx, d))
        .collect()
}

/// `scf.execute_region [-> T] { … }`: a region run once, whose blocks may branch among themselves.
fn execute_region(cx: &mut OpConv) {
    let types = result_types(cx);
    if let Some(region) = cx.find(NodeKind::Region) {
        let r = cx.region(region);
        cx.ensure_terminator(r, "scf.yield");
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.results(&types);
}

/// `scf.index_switch %i [-> T] case 2 { … } case 5 { … } default { … }`: one of the regions runs.
fn index_switch(cx: &mut OpConv) {
    use crate::parser::ir::{attr::AttrValue, loc::TokenSpanIndex};
    let index = cx.intern_type(Type::Index);
    if let Some(selector) = value_use_children(cx, cx.node()).first().copied() {
        cx.operand(selector, Some(index));
    }
    let types = result_types(cx);
    let cases: Vec<NodeId> = cx
        .children(cx.node())
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ParamItem)
        .collect();
    let mut values = Vec::new();
    for case in &cases {
        if let Some(value) = cx.children(*case).first().copied() {
            let id = cx.attr(value);
            values.push(
                cx.ctx()
                    .get_attr(id)
                    .cloned()
                    .unwrap_or(AttrValue::Unit(TokenSpanIndex::INVALID)),
            );
        }
    }
    let mut seen: Vec<String> = Vec::new();
    for case in &cases {
        let text = cx.text_of(*case).trim().to_owned();
        if seen.contains(&text) {
            let at = cx.at();
            cx.unsupported(at, "two cases with the same value");
        }
        seen.push(text);
    }
    let regions = cx.find_all(NodeKind::Region);
    if regions.len() != cases.len() + 1 {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                "scf.index_switch regions",
                &format!(
                    "{} (a region for each case and the default)",
                    cases.len() + 1
                ),
                regions.len(),
            ),
        );
    }
    for region in regions {
        let r = cx.region(region);
        cx.ensure_terminator(r, "scf.yield");
    }
    let list = cx.intern_attr(AttrValue::List(values, TokenSpanIndex::INVALID));
    cx.set_attr("cases", list);
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.results(&types);
}

/// The operands of the `OperandList` children of the op, as `index` values: bounds and steps.
fn bound_lists(cx: &mut OpConv, want: usize, count: usize, name: &str) -> Vec<NodeId> {
    let index = cx.intern_type(Type::Index);
    let lists = cx.find_all(NodeKind::OperandList);
    for &list in lists.iter().take(want) {
        let got = value_use_children(cx, list).len();
        cx.operands(list, Some(index));
        if got != count {
            let at = cx.at();
            cx.error(
                at,
                UnexpectedOperandCount::diag(
                    name,
                    &format!("{count} (one per induction variable)"),
                    got,
                ),
            );
        }
    }
    lists
}

/// `scf.parallel (%i) = (%lb) to (%ub) step (%st) [init (%z) -> T] { … scf.reduce … }`
fn parallel(cx: &mut OpConv) {
    let names = induction_names(cx);
    let index = cx.intern_type(Type::Index);
    let lists = bound_lists(cx, 3, names.len(), "scf.parallel bounds");
    let declared = result_types(cx);
    let mut inits = 0;
    if let Some(&list) = lists.get(3) {
        for (i, u) in value_use_children(cx, list).into_iter().enumerate() {
            cx.operand(u, declared.get(i).copied());
            inits += 1;
        }
    }
    if inits != declared.len() {
        let at = cx.at();
        cx.error(
            at,
            ResultArityMismatch::diag("scf.parallel", declared.len(), inits),
        );
    }
    if let Some(region) = cx.find(NodeKind::Region) {
        let entry: Vec<(String, TypeId)> = names.into_iter().map(|n| (n, index)).collect();
        let r = cx.region_with(region, RegionKind::SsaCfg, &entry);
        cx.ensure_terminator(r, "scf.reduce");
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.results(&declared);
}

/// `scf.forall (%i, %j) in (%n, %m) { … }`, `scf.forall (%i) = (%lb) to (%ub) step (%st) { … }`, and either with
/// `shared_outs(%o = %t) -> (tensor<…>)`: tensors each iteration fills a slice of, which the loop gives.
fn forall(cx: &mut OpConv) {
    let names = induction_names(cx);
    let index = cx.intern_type(Type::Index);
    let wanted = cx.find_all(NodeKind::OperandList).len();
    bound_lists(cx, wanted, names.len(), "scf.forall bounds");
    let declared = result_types(cx);
    let mut entry: Vec<(String, TypeId)> = names.into_iter().map(|n| (n, index)).collect();
    // the second list of names is the shared outs
    let lists = cx.find_all(NodeKind::ParamList);
    let mut given = 0;
    if let Some(&list) = lists.get(1) {
        let items: Vec<NodeId> = cx
            .children(list)
            .into_iter()
            .filter(|&n| cx.kind(n) == NodeKind::ParamItem)
            .collect();
        for item in items {
            let name = cx
                .find_in(item, NodeKind::ValueDef)
                .map(|d| var_name(cx, d))
                .unwrap_or_default();
            let init = cx.find_in(item, NodeKind::ValueUse);
            let ty = match init {
                Some(init) => {
                    let v = cx.operand(init, declared.get(given).copied());
                    cx.value_ty(v)
                }
                None => TypeId::POISON,
            };
            entry.push((name, ty));
            given += 1;
        }
    }
    if given != declared.len() {
        let at = cx.at();
        cx.error(
            at,
            ResultArityMismatch::diag("scf.forall", declared.len(), given),
        );
    }
    if let Some(region) = cx.find(NodeKind::Region) {
        let r = cx.region_with(region, RegionKind::SsaCfg, &entry);
        cx.ensure_terminator(
            r,
            if declared.is_empty() {
                "scf.yield"
            } else {
                "scf.forall.in_parallel"
            },
        );
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.results(&declared);
}

/// `scf.reduce(%x : T) { ^bb0(%a: T, %b: T): … scf.reduce.return %c : T }`: how the values of the iterations
/// of a `parallel` are combined, one region for each value.
fn reduce(cx: &mut OpConv) {
    let items: Vec<NodeId> = cx
        .children(cx.node())
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ParamItem)
        .collect();
    let mut count = 0;
    for item in items {
        let use_node = cx.find_in(item, NodeKind::ValueUse);
        let ty_node = cx
            .children(item)
            .into_iter()
            .find(|&n| cx.kind(n) != NodeKind::ValueUse);
        if let (Some(u), Some(t)) = (use_node, ty_node) {
            let ty = cx.ty(t);
            cx.operand(u, Some(ty));
            count += 1;
        }
    }
    let regions = cx.find_all(NodeKind::Region);
    if regions.len() != count {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                "scf.reduce regions",
                &format!("{count} (one for each value)"),
                regions.len(),
            ),
        );
    }
    for region in regions {
        cx.region(region);
    }
    cx.results(&[]);
}

// MARK: Yields against the op that owns them

fn operand_types(cx: &CheckCx, op: OpId) -> Vec<TypeId> {
    let m = cx.module();
    m.op(op)
        .operands
        .iter()
        .map(|u| m.value(u.value).ty)
        .collect()
}

/// Each yield matches what its op produces; each `scf.condition` what its loop produces.
fn check_yields(cx: &mut CheckCx, ops: &[OpId]) {
    for &op in ops {
        let m = cx.module();
        let name = m.get_string(m.op(op).name);
        if !matches!(
            name,
            "scf.yield" | "scf.condition" | "scf.reduce" | "scf.reduce.return"
        ) {
            continue;
        }
        // the op around the region the terminator sits in
        let Some(block) = m.blocks.get(m.op(op).parent) else {
            continue;
        };
        let region = block.parent;
        let Some(owner) = m.regions.get(region).map(|r| r.parent) else {
            continue;
        };
        let Some(owner_op) = m.ops.get(owner) else {
            continue;
        };
        let owner_name = m.get_string(owner_op.name);

        let expected: Option<Vec<TypeId>> = match (name, owner_name) {
            ("scf.yield", "scf.for") => Some(
                owner_op
                    .results
                    .iter()
                    .map(|(v, _)| m.value(*v).ty)
                    .collect(),
            ),
            // the after region sends values back to the before region's arguments
            ("scf.yield", "scf.while") if owner_op.regions.get(1) == Some(&region) => {
                Some(operand_types(cx, owner))
            }
            // a region that runs once or is chosen: what it yields is what the op gives
            ("scf.yield", "scf.execute_region" | "scf.index_switch") => Some(
                owner_op
                    .results
                    .iter()
                    .map(|(v, _)| m.value(*v).ty)
                    .collect(),
            ),
            ("scf.yield", "scf.forall" | "scf.forall.in_parallel") => Some(Vec::new()),
            // the end of a parallel body hands the values to be combined, of the types the loop gives
            ("scf.reduce", "scf.parallel") => Some(
                owner_op
                    .results
                    .iter()
                    .map(|(v, _)| m.value(*v).ty)
                    .collect(),
            ),
            // a reduction region gives back one value of the type it combines
            ("scf.reduce.return", "scf.reduce") => owner_op
                .regions
                .iter()
                .position(|r| *r == region)
                .and_then(|i| owner_op.operands.get(i))
                .map(|u| vec![m.value(u.value).ty]),
            ("scf.condition", "scf.while") => Some(
                owner_op
                    .results
                    .iter()
                    .map(|(v, _)| m.value(*v).ty)
                    .collect(),
            ),
            _ => None,
        };
        let Some(expected) = expected else { continue };

        // `scf.condition(%c) args`: the first operand is the condition
        let skip = usize::from(name == "scf.condition");
        let got: Vec<TypeId> = operand_types(cx, op).into_iter().skip(skip).collect();
        if got.len() != expected.len() {
            cx.error_at_op(
                op,
                YieldArityMismatch::diag(&got.len().to_string(), &expected.len().to_string()),
            );
            continue;
        }
        for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
            if g != e {
                let (found, want) = (cx.type_string(*g), cx.type_string(*e));
                cx.error_at_op(op, YieldTypeMismatch::diag(i, &found, &want));
            }
        }
    }
}
