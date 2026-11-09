use super::*;

/// `audit-ownership`: every place the program says it knows better than the check, so a review can find
/// them: a parameter marked `{alias}`, an op marked `{unchecked}`, a `memref.leak`, and the functions whose declaration says they make or free blocks
/// (`{track}`, `{untrack}`: the debugging runtime takes their word).
#[derive(Clone, Copy, Default)]
pub struct AuditOwnershipPass;

impl Pass for AuditOwnershipPass {
    fn name(&self) -> &'static str {
        "audit-ownership"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let (module, ctx) = (cx.module(), cx.ctx());
        let m = Matchers::new(module, ctx);
        let names = rep::MapCx { module, ctx };
        let (mut unchecked, mut aliased, mut leaked, mut tracked) = (0, 0, 0, 0);
        let mut text = String::new();
        for f in ops_under(module, target).into_iter().filter(|&o| module.get_string(module.op(o).name) == "func.func") {
            let fname = module.get_ident(module.op(f).sym_name);
            if let Some(modes) = parameter_modes(module, ctx, f) {
                for (i, mode) in modes.iter().enumerate() {
                    if *mode == Some("alias") {
                        aliased += 1;
                        text.push_str(&format!("alias      @{fname}: parameter {}\n", i + 1));
                    }
                }
            }
            let said = crate::parser::passes::track::declared_effects(module, ctx, f);
            if said.track.is_some() {
                tracked += 1;
                text.push_str(&format!("track      @{fname}: result\n"));
            }
            for i in &said.untrack {
                tracked += 1;
                text.push_str(&format!("untrack    @{fname}: parameter {}\n", i + 1));
            }
            for op in ops_under(module, f) {
                let name = module.get_string(module.op(op).name);
                let first = module.op(op).operands.first().map(|u| names.value_name(u.value)).unwrap_or_default();
                if m.attr(op, "unchecked").is_some() {
                    unchecked += 1;
                    text.push_str(&format!("unchecked  @{fname}: {name} {first}\n"));
                }
                if name == "memref.leak" {
                    leaked += 1;
                    text.push_str(&format!("leak       @{fname}: {name} {first}\n"));
                }
            }
        }
        text.push_str(&format!("{unchecked} unchecked, {aliased} alias, {leaked} leak, {tracked} tracked\n"));
        EXPLAINED.with(|c| match c.borrow_mut().as_mut() {
            Some(buffer) => buffer.push_str(&text),
            None => print!("{text}"),
        });
        Ok(())
    }
}

thread_local! {
    /// Where `explain-ownership` puts its text instead of printing it, for a test that wants to read it.
    pub(super) static EXPLAINED: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}
