//! `cf`: branches between the blocks of a region.

use std::panic::Location;

use super::super::{Attr, Block, Builder, OpBuilder, Value};
use crate::parser::ir::template::Template;

impl Builder {
    /// Whether `args` are what `target` takes (and `target` is in the region being built).
    fn check_branch(
        &mut self,
        op: &str,
        target: Block,
        args: &[Value],
        at: &'static Location<'static>,
    ) -> bool {
        if args.iter().any(|a| a.is_poison()) {
            return false;
        }
        let region = self.module.block(self.block).parent;
        if self.module.blocks.get(target.0).is_none()
            || self.module.block(target.0).parent != region
        {
            self.fail(Some(op), "the target is a block of another region", at);
            return false;
        }
        let wanted: Vec<_> = self.block_args(target).into_vec();
        let label = self.module.get_ident(self.module.block(target.0).label);
        if wanted.len() != args.len() {
            self.fail(
                Some(op),
                format!(
                    "block `{label}` takes {} argument(s), {} passed",
                    wanted.len(),
                    args.len()
                ),
                at,
            );
            return false;
        }
        for (i, (have, want)) in args.iter().zip(&wanted).enumerate() {
            if have.ty != want.ty {
                let (have, want) = (self.type_string(have.ty), self.type_string(want.ty));
                self.fail(
                    Some(op),
                    format!(
                        "argument {} passed to block `{label}` is {have}, it takes {want}",
                        i + 1
                    ),
                    at,
                );
                return false;
            }
        }
        true
    }
}

/// The `cf` dialect: the branches that end the blocks of a region.
///
/// ```
/// # use dark_lang_dil::builder::prelude::*;
/// let mut b = Builder::new();
/// let i32 = b.i32();
/// b.func("abs").arg("x", i32).returns(&[i32]).define(|b, a| {
///     let zero = b.const_int(i32, 0);
///     let negative = b.cmpi(IntPredicate::Slt, a[0], zero);
///     let (flip, done) = (b.block(&[]), b.block(&[i32]));
///     b.cond_br(negative, (flip, &[]), (done, &[a[0]]));
///     b.at(flip);
///     let negated = b.subi(zero, a[0]);
///     b.br(done, &[negated]);
///     b.at(done);
///     let result = b.block_arg(done, 0);
///     b.ret(&[result]);
/// });
/// ```
pub trait CfOps {
    /// `cf.br ^target(args)`
    fn br(&mut self, target: Block, args: &[Value]);
    /// `cf.cond_br %cond, ^then(args), ^else(args)`
    fn cond_br(&mut self, cond: Value, then: (Block, &[Value]), otherwise: (Block, &[Value]));
    /// `cf.switch %flag : T, [default: ^d, 1: ^a, 2: ^b]`
    fn switch(
        &mut self,
        flag: Value,
        default: (Block, &[Value]),
        cases: &[(i128, Block, &[Value])],
    );
    /// `cf.panic "message"`: ends the call with `message`, whose values are `values` in order. `labels` are `(part, text, values)`: the parts of the capture
    /// table the op is tagged with (see [`Builder::loc_tagged`]) that the report marks, each with its text and the values that text takes after the message's.
    fn panic(
        &mut self,
        message: &Template,
        values: &[Value],
        labels: &[(&str, &Template, &[Value])],
    );
    /// `cf.assert %cond, "message"`: the same, if `cond` is false.
    fn assert(
        &mut self,
        cond: Value,
        message: &Template,
        values: &[Value],
        labels: &[(&str, &Template, &[Value])],
    );
    /// [`assert`](Self::assert) as the op `name`, one of those [`is_assert`](crate::parser::dialects::cf::is_assert) knows.
    #[track_caller]
    fn trap_unless(
        &mut self,
        name: &'static str,
        cond: Value,
        message: &Template,
        values: &[Value],
        labels: &[(&str, &Template, &[Value])],
    );
}

impl Builder {
    /// The operands and attributes of a message with labels, and why they do not fit if they do not.
    fn message_parts(
        &mut self,
        op: &str,
        message: &Template,
        values: &[Value],
        labels: &[(&str, &Template, &[Value])],
        at: &'static Location<'static>,
    ) -> Option<(Vec<Value>, Attr, Option<Attr>)> {
        let mut all: Vec<Value> = Vec::new();
        let expect = |me: &mut Builder,
                      what: &str,
                      template: &Template,
                      given: &[Value],
                      all: &mut Vec<Value>| {
            if template.operand_count() != given.len() {
                me.fail(
                    Some(op),
                    format!(
                        "{what} takes {} value(s), {} given",
                        template.operand_count(),
                        given.len()
                    ),
                    at,
                );
                return false;
            }
            all.extend_from_slice(given);
            true
        };
        if !expect(self, "the message", message, values, &mut all) {
            return None;
        }
        let mut texts = Vec::new();
        for (part, template, given) in labels {
            if !expect(
                self,
                &format!("the label `{part}`"),
                template,
                given,
                &mut all,
            ) {
                return None;
            }
            texts.push(Attr::str(*part));
            texts.push(Attr::str(template.to_text()));
        }
        if all.iter().any(|v| v.is_poison()) {
            return None;
        }
        Some((
            all,
            Attr::str(message.to_text()),
            (!texts.is_empty()).then(|| Attr::list(texts)),
        ))
    }
}

impl CfOps for Builder {
    #[track_caller]
    fn panic(
        &mut self,
        message: &Template,
        values: &[Value],
        labels: &[(&str, &Template, &[Value])],
    ) {
        let at = Location::caller();
        let Some((all, msg, labels)) = self.message_parts("cf.panic", message, values, labels, at)
        else {
            return;
        };
        let mut op = OpBuilder::start(self, "cf.panic", at)
            .operands(&all)
            .attr("msg", msg);
        if let Some(labels) = labels {
            op = op.attr("labels", labels);
        }
        op.build();
    }

    #[track_caller]
    fn assert(
        &mut self,
        cond: Value,
        message: &Template,
        values: &[Value],
        labels: &[(&str, &Template, &[Value])],
    ) {
        self.trap_unless("cf.assert", cond, message, values, labels);
    }

    #[track_caller]
    fn trap_unless(
        &mut self,
        name: &'static str,
        cond: Value,
        message: &Template,
        values: &[Value],
        labels: &[(&str, &Template, &[Value])],
    ) {
        let at = Location::caller();
        if cond.is_poison() {
            return;
        }
        let Some((all, msg, labels)) = self.message_parts(name, message, values, labels, at)
        else {
            return;
        };
        let mut op = OpBuilder::start(self, name, at)
            .operand(cond)
            .operands(&all)
            .attr("msg", msg);
        if let Some(labels) = labels {
            op = op.attr("labels", labels);
        }
        op.build();
    }

    #[track_caller]
    fn br(&mut self, target: Block, args: &[Value]) {
        let at = Location::caller();
        if !self.check_branch("cf.br", target, args, at) {
            return;
        }
        OpBuilder::start(self, "cf.br", at)
            .successor(target, args)
            .build();
    }

    #[track_caller]
    fn cond_br(&mut self, cond: Value, then: (Block, &[Value]), otherwise: (Block, &[Value])) {
        let at = Location::caller();
        if cond.is_poison() {
            return;
        }
        if !self.is_bool_like(cond.ty) || self.kind(cond.ty) != super::super::TyKind::Int(1) {
            let found = self.type_string(cond.ty);
            self.fail(
                Some("cf.cond_br"),
                format!("the condition must be i1, found {found}"),
                at,
            );
            return;
        }
        if !self.check_branch("cf.cond_br", then.0, then.1, at)
            || !self.check_branch("cf.cond_br", otherwise.0, otherwise.1, at)
        {
            return;
        }
        OpBuilder::start(self, "cf.cond_br", at)
            .operand(cond)
            .successor(then.0, then.1)
            .successor(otherwise.0, otherwise.1)
            .build();
    }

    #[track_caller]
    fn switch(
        &mut self,
        flag: Value,
        default: (Block, &[Value]),
        cases: &[(i128, Block, &[Value])],
    ) {
        let at = Location::caller();
        if flag.is_poison() {
            return;
        }
        if !self.is_int_like(flag.ty) || self.element(flag.ty) != flag.ty {
            let found = self.type_string(flag.ty);
            self.fail(
                Some("cf.switch"),
                format!("the flag must be an integer, found {found}"),
                at,
            );
            return;
        }
        let mut ok = self.check_branch("cf.switch", default.0, default.1, at);
        for &(_, block, args) in cases {
            ok &= self.check_branch("cf.switch", block, args, at);
        }
        if !ok {
            return;
        }
        let values = Attr::List(
            cases
                .iter()
                .map(|&(v, ..)| Attr::int_of(flag.ty, v))
                .collect(),
        );
        let mut op = OpBuilder::start(self, "cf.switch", at)
            .operand(flag)
            .successor(default.0, default.1);
        for &(_, block, args) in cases {
            op = op.successor(block, args);
        }
        op.attr("case_values", values).build();
    }
}
