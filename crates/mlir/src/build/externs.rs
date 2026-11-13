//! The functions the host provides, declared where the program calls them.

use super::*;

/// A declaration for for each name the host provides (`Module::externs`) that the program calls and does not declare, with the types of the first call;
/// the memory checks and the allocator of the VM's runtime are among them.
pub(super) fn declare<'c>(
    context: &'c Context,
    module: &dark_lang_dil::parser::ir::module::Module,
    dil: &dark_lang_dil::parser::ir::context::Context,
    main: &mut Builder<'c, '_>,
    body: &BlockRef<'c, '_>,
) -> Result<(), String> {
    if module.externs.is_empty() {
        return Ok(());
    }
    let defined: std::collections::HashSet<_> = module
        .block_ops(module.module_block())
        .filter(|&op| module.op(op).sym_name.is_valid())
        .map(|op| module.op(op).sym_name)
        .collect();
    let mut seen = std::collections::BTreeSet::new();
    let call = module.keys.callee;
    let mut order = Vec::new();
    for (_, op) in module.ops.iter() {
        if module.get_string(op.name) != "func.call" {
            continue;
        }
        let Some(AttrValue::Dict(items, _)) = dil.get_attr(op.attrs) else {
            continue;
        };
        let Some(AttrValue::SymbolRef(path, _)) = items
            .iter()
            .find(|(k, _)| *k == call)
            .and_then(|(_, v)| dil.get_attr(*v))
        else {
            continue;
        };
        let [name] = path.as_slice() else { continue };
        if !module.externs.contains_key(name) || defined.contains(name) || !seen.insert(*name) {
            continue;
        }
        order.push((*name, op.operands.iter().map(|u| module.value(u.value).ty).collect::<Vec<_>>(), op.results.iter().map(|(v, _)| module.value(*v).ty).collect::<Vec<_>>()));
    }
    for (name, inputs, outputs) in order {
        let text = module.get_ident(name).to_owned();
        let inputs = inputs.iter().map(|&t| main.ty(t)).collect::<Result<Vec<_>, _>>()?;
        let outputs = outputs.iter().map(|&t| main.ty(t)).collect::<Result<Vec<_>, _>>()?;
        let function_type = melior::ir::r#type::FunctionType::new(context, &inputs, &outputs);
        let mut attributes = vec![
            (Identifier::new(context, "sym_name"), StringAttribute::new(context, &text).into()),
            (Identifier::new(context, "function_type"), TypeAttribute::new(function_type.into()).into()),
            (Identifier::new(context, "sym_visibility"), StringAttribute::new(context, "private").into()),
        ];
        // what ends the program does not return, and is not worth optimizing for: said so to LLVM
        if text == "__internal_dark_index" || text == "__internal_dark_bounds" {
            let flags: Vec<Attribute<'c>> = ["noreturn", "cold", "nounwind"]
                .iter()
                .map(|f| StringAttribute::new(context, f).into())
                .collect();
            attributes.push((Identifier::new(context, "passthrough"), ArrayAttribute::new(context, &flags).into()));
        }
        let declaration = OperationBuilder::new("func.func", Location::unknown(context))
            .add_attributes(&attributes)
            .add_regions([Region::new()])
            .build()
            .map_err(|e| format!("{e}"))?;
        body.append_operation(declaration);
    }
    Ok(())
}
