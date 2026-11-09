//! `lower-asserts`: `cf.assert %ok, f"…"` as the code for a backend: a branch on `%ok` to the rest of the block, or to a block of its own that ends in
//! the `cf.panic` with the same message, labels and values (and the same place: the op's location and its capture table). A comparison feeding the branch is
//! an ordinary one, so LLVM folds it when it can show the assert holds, and the block that panics is cold.

use crate::parser::{
    ir::attr::AttrValue,
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet},
};

pub fn lower_asserts() -> PatternPass {
    let mut set = PatternSet::new();
    set.on("cf.assert").named("lower-assert").run(|rw, op| {
        let data = rw.module().op(op);
        let (cond, values) = (
            data.operands.first()?.value,
            data.operands
                .iter()
                .skip(1)
                .map(|u| u.value)
                .collect::<Vec<_>>(),
        );
        let entry = data.parent;
        let after = data.next;
        if !after.is_valid() {
            return None;
        }
        // the attributes the panic keeps
        let mut spec = OpSpec::new("cf.panic").operands(&values);
        if let Some(AttrValue::Dict(items, _)) = rw.ctx().get_attr(data.attrs).cloned() {
            for (key, value) in items {
                match rw.module().get_string(key) {
                    "msg" => spec = spec.attr("msg", value),
                    "labels" => spec = spec.attr("labels", value),
                    _ => {}
                }
            }
        }
        let region = rw.module().block(entry).parent;
        let go = rw.split_block(after);
        let bad = rw.create_block(region, Some(entry), &[]);
        let panic = rw.create_at_end(bad, spec);
        rw.editor.copy_loc(panic, op);
        rw.editor.copy_name_span(panic, op);
        let branch = rw.create_at_end(
            entry,
            OpSpec::new("cf.cond_br")
                .operand(cond)
                .successor(go, &[])
                .successor(bad, &[]),
        );
        rw.editor.copy_loc(branch, op);
        rw.editor.copy_name_span(branch, op);
        rw.erase(op);
        Some(())
    });
    PatternPass::new("lower-asserts", set).with_config(GreedyConfig {
        reseed: false,
        erase_trivially_dead: false,
        ..GreedyConfig::default()
    })
}
