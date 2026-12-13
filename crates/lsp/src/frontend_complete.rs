//! Completion that needs the type a position expects or an expression's type:
//!
//! - `a: Color = .|`, `paint(.|)`, `return .|`, `c == .|`, `Q.{ c = .| }`, `match c { .| }` list the variants
//!   (and static functions) of the *expected* type. The checker cannot say what a half-typed `.` expects, so the
//!   expectation is derived from declarations: annotation, parameter, return type, field, scrutinee.
//! - `p.len2().|` / `a.b.|` complete on the type of a call or field chain.
//! - `use std.core.|` completes module paths.

use dark_lang_frontend::types::subst::subst;
use dark_lang_frontend::comptime::value::CtValue;
use dark_lang_frontend::doc::ResolvedLink;
use dark_lang_frontend::ids::{EntityId, TypeId};
use dark_lang_frontend::types::header::Header;
use dark_lang_frontend::types::ty::Type;
use dark_lang_frontend::units::entity::EntityKind;
use lsp_types::{CompletionItem, CompletionItemKind};

use crate::frontend_doc::DkAnalysis;

thread_local! {
    /// Depth of nested initializer typing: `v := v.x`-style cycles in broken code must end.
    static DEPTH: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Runs `f` unless initializer typing is already nested too deeply (aliases of aliases are short; cycles are not).
fn guarded<R>(f: impl FnOnce() -> Option<R>) -> Option<R> {
    if DEPTH.get() >= 8 {
        return None;
    }
    DEPTH.set(DEPTH.get() + 1);
    let r = f();
    DEPTH.set(DEPTH.get() - 1);
    r
}

fn is_id(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// The identifier that ends `s` (empty when `s` does not end in one).
fn trailing_ident(s: &str) -> &str {
    let start = s.bytes().rposition(|b| !is_id(b)).map_or(0, |i| i + 1);
    &s[start..]
}

/// The `a.b.c` chain that ends `s` (identifiers joined by dots, no spaces).
fn trailing_path(s: &str) -> &str {
    let start = s.bytes().rposition(|b| !(is_id(b) || b == b'.')).map_or(0, |i| i + 1);
    s[start..].trim_start_matches('.')
}

/// Index of the innermost bracket that is still open at the end of `text` (skipping strings and comments).
fn innermost_opener(text: &str) -> Option<(usize, u8)> {
    let bytes = text.as_bytes();
    let mut stack: Vec<(usize, u8)> = Vec::new();
    let (mut i, mut in_str) = (0usize, false);
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_str => i += 1,
            b'"' => in_str = !in_str,
            b'/' if !in_str && bytes.get(i + 1) == Some(&b'/') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            b'(' | b'[' | b'{' if !in_str => stack.push((i, bytes[i])),
            b')' | b']' | b'}' if !in_str => {
                stack.pop();
            }
            _ => {}
        }
        i += 1;
    }
    stack.pop()
}

/// Index of the `(` matching the `)` that ends `t`.
fn matching_open_paren(t: &str) -> Option<usize> {
    let bytes = t.as_bytes();
    let mut depth = 0i32;
    for i in (0..bytes.len()).rev() {
        match bytes[i] {
            b')' => depth += 1,
            b'(' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

impl DkAnalysis {
    /// The nominal entity a type denotes (`Option(i64)` -> `Option`; refinements look through to their base).
    pub(crate) fn nominal_entity(&self, ty: TypeId) -> Option<EntityId> {
        let session = &self.frontend.session;
        match session.types.get(ty) {
            Type::Nominal { entity, .. } => Some(*entity),
            Type::Within { base, .. } => self.nominal_entity(*base),
            _ => None,
        }
    }

    /// The entity a written path denotes: the doc-link resolution, then (for a single name) anything the file can
    /// see through its prelude. Import aliases are followed to the item they name.
    pub(crate) fn resolve_path_entity(&self, path: &str, owner: Option<EntityId>) -> Option<EntityId> {
        let session = &self.frontend.session;
        match session.resolve_doc_link(self.file, owner, path) {
            ResolvedLink::Entity(e) => return Some(e),
            ResolvedLink::OverloadSet(v) if !v.is_empty() => return Some(v[0]),
            _ => {}
        }
        if path.is_empty() || path.contains('.') {
            return None;
        }
        let id = session.stores.identifiers().intern(path);
        let mut e = *self.lookup_visible_entities(id).first()?;
        // Follow `use .vec.{ Vec }` style aliases to the declaration.
        for _ in 0..4 {
            let ent = *session.entities.get(e);
            let dark_lang_frontend::units::entity::EntityKind::Import(
                dark_lang_frontend::units::entity::Import::Item { from, item },
            ) = ent.kind
            else {
                break;
            };
            let next = *session.sources.get(from).scope.get()?.get(item).first()?;
            if next == e {
                break;
            }
            e = next;
        }
        Some(e)
    }

    /// Entity a type written as text names (`Color`, `Option(i64)`, `std.dict.Dict(..)`).
    fn entity_of_type_text(&self, text: &str, at: usize) -> Option<EntityId> {
        let head = text.trim().trim_start_matches(['*', '&']);
        let end = head.find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.')).unwrap_or(head.len());
        let head = &head[..end];
        if head.is_empty() {
            return None;
        }
        let owner = self.enclosing_entity_at_offset(at.saturating_sub(1));
        self.resolve_path_entity(head, owner)
    }

    /// Type of the expression that ends at byte `end`: a local / parameter, a field chain, or a call.
    pub(crate) fn expr_type_ending_at(&self, end: usize) -> Option<TypeId> {
        let session = &self.frontend.session;
        let t = self.text.get(..end)?.trim_end();
        let e = t.len();
        if t.ends_with('"') {
            // a string literal
            let owner = self.enclosing_entity_at_offset(e.saturating_sub(1));
            let ResolvedLink::Entity(str_) = session.resolve_doc_link(self.file, owner, "str") else { return None };
            return Some(session.entities.nominal_type(str_, &session.types));
        }
        if t.ends_with(')') {
            let open = matching_open_paren(t)?;
            let callee = t[..open].trim_end();
            let name = trailing_ident(callee);
            if name.is_empty() {
                return None;
            }
            let before = &callee[..callee.len() - name.len()];
            if let Some(recv) = before.strip_suffix('.') {
                // `Type.assoc()`: the function is looked up on the named type itself.
                let recv_ty = match self.type_named_by_receiver(recv.len()) {
                    Some(te) => session.entities.nominal_type(te, &session.types),
                    // `value.method()`: on the receiver's type.
                    None => self.expr_type_ending_at(recv.len())?,
                };
                let f = self.method_named(recv_ty, name).or_else(|| {
                    self.free_methods_for(recv_ty).into_iter().find(|(n, _)| n == name).map(|(_, e)| e)
                })?;
                return self.fn_result(f);
            }
            let owner = self.enclosing_entity_at_offset(e.saturating_sub(1));
            // (`Vec(i64)` is a type, not a value of `type`: type receivers are completed from the type)
            self.resolve_path_entity(trailing_path(callee), owner)
                .and_then(|f| self.fn_result(f))
                .filter(|&t| t != session.types.type_type())
        } else {
            let name = trailing_ident(t);
            if name.is_empty() {
                return None;
            }
            let before = &t[..e - name.len()];
            if let Some(recv) = before.strip_suffix('.') {
                let recv_ty = self.expr_type_ending_at(recv.len())?;
                return self.field_type(recv_ty, name);
            }
            self.receiver_type_before(e).or_else(|| self.binding_type(name, e))
        }
    }

    /// The type of the name `name` read at `at`, from how it is declared: for bodies the checker hasn't typed (a `#code`
    /// quote, a `#for` or `#match` over a type's record, which are checked only once expanded).
    pub(crate) fn binding_type(&self, name: &str, at: usize) -> Option<TypeId> {
        self.binding_type_in(name, at, 0)
    }

    fn binding_type_in(&self, name: &str, at: usize, depth: usize) -> Option<TypeId> {
        if depth > 6 || name.is_empty() {
            return None;
        }
        let session = &self.frontend.session;
        let before = self.text.get(..at)?;
        let whole = |i: usize| i == 0 || !before.as_bytes()[i - 1].is_ascii_alphanumeric() && before.as_bytes()[i - 1] != b'_';
        // the nearest of: `for name in xs`, `.variant(name)`, `name: T`, `name := T.{`
        let looped = before.rfind(&format!("for {name} in "));
        let matched = before.match_indices(&format!("({name})")).filter(|&(i, _)| {
            let variant = trailing_ident(&before[..i]);
            !variant.is_empty() && before[..i - variant.len()].ends_with('.')
        }).map(|(i, _)| i).last();
        let declared = [format!("{name}: "), format!("{name} := ")]
            .iter()
            .filter_map(|p| before.rmatch_indices(p.as_str()).find(|&(i, _)| whole(i)).map(|(i, m)| (i, i + m.len())))
            .max();
        let nearest = looped.into_iter().chain(matched).chain(declared.map(|d| d.0)).max()?;
        if Some(nearest) == looped {
            let rest = &before[nearest + "for  in ".len() + name.len()..];
            let xs = rest.split(['{', '\n']).next()?.trim();
            let of = self.value_type(xs, nearest, depth + 1)?;
            return match session.types.get(of) {
                Type::Array { elem, .. } => Some(*elem),
                Type::Nominal { args, .. } => match args.first() {
                    Some(CtValue::Type(t)) => Some(*t),
                    _ => None,
                },
                _ => None,
            };
        }
        if Some(nearest) == matched {
            let variant = trailing_ident(&before[..nearest]);
            let head = &before[..nearest - variant.len() - 1];
            let subject = &head[head.rfind("match ")? + "match ".len()..];
            let subject = subject.split(['{', '\n']).next()?.trim();
            let of = self.value_type(subject, nearest - variant.len() - 1, depth + 1)?;
            let Type::Nominal { entity, args } = session.types.get(of) else { return None };
            let Some(Header::Enum(h)) = session.entities.header(*entity) else { return None };
            let held = h.variants.iter().find(|v| session.stores.identifiers().get(v.name) == variant)?.payload.first().copied()?;
            return Some(subst(session, held, *entity, args));
        }
        let (_, after) = declared?;
        let written: String =
            before[after..].chars().take_while(|c| c.is_alphanumeric() || matches!(c, '_' | '.')).collect();
        let type_name = written.trim_end_matches('.');
        let owner = self.enclosing_entity_at_offset(at.saturating_sub(1));
        let entity = self.resolve_path_entity(type_name, owner)?;
        match session.entities.get(entity).kind {
            EntityKind::Struct | EntityKind::Enum | EntityKind::Union => {
                Some(session.entities.nominal_type(entity, &session.types))
            }
            EntityKind::Function(_) => self.fn_result(entity),
            _ => None,
        }
    }

    /// The type of the written chain `a.b.*.c` (read at `at`), a type's reflection record (`T.Info`) included.
    fn value_type(&self, written: &str, at: usize, depth: usize) -> Option<TypeId> {
        let session = &self.frontend.session;
        let mut parts = written.split('.');
        let first = parts.next()?;
        let mut rest: Vec<&str> = parts.collect();
        let mut ty = match rest.iter().position(|&p| p == "Info") {
            Some(info) => {
                rest.drain(..=info);
                self.type_info_type()?
            }
            None => self.binding_type_in(first, at, depth)?,
        };
        for part in rest {
            ty = match (part, session.types.get(ty)) {
                ("*", Type::Ptr { pointee }) => *pointee,
                // `Ptr(T)` is a library struct holding the pointer
                ("*", Type::Nominal { args, .. }) => match args.first() {
                    Some(CtValue::Type(t)) => *t,
                    _ => return None,
                },
                _ => self.field_type(ty, part)?,
            };
        }
        Some(ty)
    }

    fn method_named(&self, ty: TypeId, name: &str) -> Option<EntityId> {
        let session = &self.frontend.session;
        let mut tys = vec![ty];
        if let Type::Ptr { pointee } = session.types.get(ty) {
            tys.push(*pointee);
        }
        tys.into_iter()
            .flat_map(|t| self.extension_members_for(t))
            .find(|(n, _)| n == name)
            .map(|(_, e)| e)
    }

    fn fn_result(&self, f: EntityId) -> Option<TypeId> {
        match self.frontend.session.entities.header(f) {
            Some(Header::Function(h)) => h.result.filter(|t| !matches!(self.frontend.session.types.get(*t), Type::Error)),
            _ => None,
        }
    }

    fn field_type(&self, ty: TypeId, name: &str) -> Option<TypeId> {
        let session = &self.frontend.session;
        let mut tys = vec![ty];
        if let Type::Ptr { pointee } = session.types.get(ty) {
            tys.push(*pointee);
        }
        for t in tys {
            if let Type::Nominal { entity, .. } = session.types.get(t)
                && let Some(Header::Record(h)) = session.entities.header(*entity)
                && let Some(f) = h.fields.iter().find(|f| session.stores.identifiers().get(f.name) == name)
            {
                return Some(f.ty);
            }
        }
        None
    }

    /// The type a `.name` written with its dot at byte `dot` is expected to have, as a nominal entity.
    pub(crate) fn expected_entity_for_dot(&self, dot: usize) -> Option<EntityId> {
        let session = &self.frontend.session;
        let before = self.text.get(..dot)?;
        let t = before.trim_end();
        let owner = self.enclosing_entity_at_offset(dot.saturating_sub(1));
        let of_ty = |ty: Option<TypeId>| ty.and_then(|t| self.nominal_entity(t));

        // `return .|`
        if t.ends_with("return") && !t[..t.len() - 6].bytes().last().is_some_and(is_id) {
            let f = owner?;
            return of_ty(self.fn_result(f));
        }
        match t.bytes().last()? {
            b'=' => {
                if t.ends_with("==") || t.ends_with("!=") {
                    // `lhs == .|`
                    return of_ty(self.expr_type_ending_at(t.len() - 2));
                }
                if t.ends_with("<=") || t.ends_with(">=") {
                    return None;
                }
                let lhs = t[..t.len() - 1].trim_end();
                let line_start = lhs.rfind('\n').map_or(0, |i| i + 1);
                let line = &lhs[line_start..];
                // Inside `Type.{ field = .| }`: the field's declared type.
                if let Some((o, b'{')) = innermost_opener(lhs) {
                    let head = self.text[..o].trim_end();
                    if let Some(ty_text) = head.strip_suffix('.') {
                        let ty_ent = self.entity_of_type_text(trailing_path(ty_text), o)?;
                        let field = trailing_ident(lhs);
                        return of_ty(self.field_type(session.entities.nominal_type(ty_ent, &session.types), field));
                    }
                }
                // `name :: fn(..) -> Type = .|`: the function's result type.
                if let Some(arrow) = line.rfind("->") {
                    return self.entity_of_type_text(&line[arrow + 2..], lhs.len());
                }
                // `name: Type = .|` (a single colon, not the `::` of a declaration).
                let lb = line.as_bytes();
                if let Some(colon) = (0..lb.len()).rev().find(|&i| {
                    lb[i] == b':' && (i == 0 || lb[i - 1] != b':') && lb.get(i + 1) != Some(&b':')
                }) && trailing_ident(line[..colon].trim_end()) != ""
                {
                    return self.entity_of_type_text(&line[colon + 1..], lhs.len());
                }
                // `target = .|` assigns to something typed.
                of_ty(self.expr_type_ending_at(lhs.len()))
            }
            b'(' | b',' | b'{' | b'}' => {
                let (o, bracket) = innermost_opener(before)?;
                match bracket {
                    b'(' => self.call_argument_entity(o, before),
                    b'{' => {
                        // `match scrutinee { .| }`
                        let head = self.text[..o].trim_end();
                        let pos = head.rfind("match")?;
                        if head[pos + 5..].contains(['\n', '{', ';']) || head[..pos].bytes().last().is_some_and(is_id) {
                            return None;
                        }
                        of_ty(self.expr_type_ending_at(head.len()))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Entity of the parameter type at the argument position of the call whose `(` is at `open`.
    fn call_argument_entity(&self, open: usize, before: &str) -> Option<EntityId> {
        let session = &self.frontend.session;
        let args = &before[open + 1..];
        // Commas at depth 0 in the arguments written so far give the argument index.
        let (mut depth, mut idx, mut in_str) = (0i32, 0usize, false);
        for b in args.bytes() {
            match b {
                b'"' => in_str = !in_str,
                b'(' | b'[' | b'{' if !in_str => depth += 1,
                b')' | b']' | b'}' if !in_str => depth -= 1,
                b',' if !in_str && depth == 0 => idx += 1,
                _ => {}
            }
        }
        let callee = self.text[..open].trim_end();
        let name = trailing_ident(callee);
        if name.is_empty() {
            return None;
        }
        let owner = self.enclosing_entity_at_offset(open.saturating_sub(1));
        let path_before = &callee[..callee.len() - name.len()];
        let (f, shift) = if let Some(recv) = path_before.strip_suffix('.') {
            let recv_path = trailing_path(recv);
            let is_type = matches!(
                session.resolve_doc_link(self.file, owner, recv_path),
                ResolvedLink::Entity(e) if matches!(
                    session.entities.get(e).kind,
                    EntityKind::Struct | EntityKind::Enum | EntityKind::Union | EntityKind::Trait
                )
            );
            if is_type {
                match session.resolve_doc_link(self.file, owner, trailing_path(callee)) {
                    ResolvedLink::Entity(f) => (f, 0),
                    _ => return None,
                }
            } else {
                let recv_ty = self.expr_type_ending_at(recv.len())?;
                (self.method_named(recv_ty, name)?, 1)
            }
        } else {
            match session.resolve_doc_link(self.file, owner, name) {
                ResolvedLink::Entity(f) => (f, 0),
                ResolvedLink::OverloadSet(v) => (*v.first()?, 0),
                _ => return None,
            }
        };
        let Some(Header::Function(h)) = session.entities.header(f) else { return None };
        let has_self = h.params.first().is_some_and(|p| p.name == session.common.self_);
        let param = h.params.get(idx + if has_self { shift } else { 0 })?;
        self.nominal_entity(param.ty)
    }

    /// Variants and static functions of the type an implicit `.name` (dot at `dot`) is expected to have.
    pub(crate) fn implicit_member_items(&self, dot: usize) -> Option<Vec<CompletionItem>> {
        let e = self.expected_entity_for_dot(dot)?;
        let items = self.type_member_items(e);
        (!items.is_empty()).then_some(items)
    }

    /// The type entity a written path (`Color`, `std.dict.Dict`) names, unless a local or parameter shadows it.
    pub(crate) fn type_named_by_receiver(&self, recv_end: usize) -> Option<EntityId> {
        let mut t = self.text.get(..recv_end)?.trim_end();
        // `Vec(i64).|`: a generic type applied to arguments names the same type.
        if t.ends_with(')') {
            t = t[..matching_open_paren(t)?].trim_end();
        }
        let path = trailing_path(t);
        if path.is_empty() || self.resolve_local_or_param_at(recv_end.saturating_sub(1)).is_some() {
            return None;
        }
        // `Self` inside `extend T { .. }` names the extended type.
        if path == "Self" {
            return self.self_type_entity(recv_end.saturating_sub(1));
        }
        let owner = self.enclosing_entity_at_offset(recv_end.saturating_sub(1));
        self.resolve_path_entity(path, owner).filter(|e| {
            matches!(self.frontend.session.entities.get(*e).kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union)
        })
    }

    /// Variants (enums) and associated functions that take no `self` of the type `e`: what `Type.|` offers.
    pub(crate) fn type_member_items(&self, e: EntityId) -> Vec<CompletionItem> {
        let session = &self.frontend.session;
        let mut items = Vec::new();
        if let Some(Header::Enum(h)) = session.entities.header(e) {
            for v in &h.variants {
                items.push(CompletionItem {
                    label: session.stores.identifiers().get(v.name).to_owned(),
                    kind: Some(CompletionItemKind::ENUM_MEMBER),
                    detail: session.entities.get(e).name.map(|n| format!("variant of {}", session.stores.identifiers().get(n))),
                    ..Default::default()
                });
            }
        }
        let nt = session.entities.nominal_type(e, &session.types);
        for (name, m) in self.extension_members_for(nt) {
            if !self.takes_self(m) {
                items.push(self.function_item(name, m, CompletionItemKind::FUNCTION));
            }
        }
        items
    }

    /// Where a member of an `extend T: Trait { .. }` goes: the members its traits ask for and it doesn't have yet, each
    /// written out, and all of them at once when there are several.
    pub(crate) fn trait_member_items(&self, offset: usize, prefix_start: usize, snippets: bool) -> Vec<CompletionItem> {
        let session = &self.frontend.session;
        let line_start = self.text[..prefix_start].rfind('\n').map_or(0, |i| i + 1);
        if !self.text[line_start..prefix_start].trim().is_empty() {
            return Vec::new();
        }
        let Some(mut ext) = self.enclosing_entity_at_offset(offset) else { return Vec::new() };
        if session.entities.get(ext).kind != EntityKind::Extension {
            let Some(owner) = session.entities.get(ext).owner else { return Vec::new() };
            ext = owner;
        }
        let Some(Header::Extension { traits, .. }) = session.entities.header(ext) else { return Vec::new() };
        let Some((tree, tokens)) = self.tree_tokens_pub() else { return Vec::new() };
        // directly inside the block's braces, not inside a member's body
        let start = crate::frontend_doc::node_span(tokens, tree, session.entities.get(ext).node).start();
        let depth = self.text[start..prefix_start]
            .lines()
            .map(|l| l.split("//").next().unwrap_or(l))
            .flat_map(str::chars)
            .fold(0i32, |depth, c| match c {
                '{' => depth + 1,
                '}' => depth - 1,
                _ => depth,
            });
        if depth != 1 {
            return Vec::new();
        }
        let written: Vec<_> = (0..session.entities.len())
            .map(|i| session.entities.get(EntityId::new(i as i32)))
            .filter(|e| e.owner == Some(ext))
            .filter_map(|e| e.name)
            .collect();
        let mut missing: Vec<(String, String, String)> = Vec::new();
        for &of in traits {
            let Type::Nominal { entity, .. } = session.types.get(of) else { continue };
            let Some(Header::Trait(header)) = session.entities.header(*entity) else { continue };
            let trait_name = session.entities.get(*entity).name.map(|n| session.stores.identifiers().get(n).to_owned()).unwrap_or_default();
            for requirement in &header.required {
                let name = session.stores.identifiers().get(requirement.name).to_owned();
                if written.contains(&requirement.name) || missing.iter().any(|(n, ..)| *n == name) {
                    continue;
                }
                let stub = dark_lang_frontend::types::traits::stub(session, requirement);
                let body = match requirement.kind {
                    dark_lang_frontend::types::traits::ReqKind::AssocType => stub.replace("<a type>", if snippets { "${0:type}" } else { "" }),
                    _ => format!("{} {{\n\t{}\n}}", stub.trim_end(), if snippets { "$0" } else { "" }),
                };
                missing.push((name, body, trait_name.clone()));
            }
        }
        let item = |label: String, text: String, detail: String, order: usize| CompletionItem {
            filter_text: Some(label.split_whitespace().next().unwrap_or("").to_owned()),
            label,
            kind: Some(CompletionItemKind::METHOD),
            detail: Some(detail),
            sort_text: Some(format!("!{order:03}")),
            insert_text: Some(text),
            insert_text_format: Some(if snippets { lsp_types::InsertTextFormat::SNIPPET } else { lsp_types::InsertTextFormat::PLAIN_TEXT }),
            ..Default::default()
        };
        let mut items: Vec<_> = missing
            .iter()
            .enumerate()
            .map(|(i, (name, body, of))| item(name.clone(), body.clone(), format!("required by `{of}`"), i + 1))
            .collect();
        if missing.len() > 1 {
            // only the first stop is kept: one snippet has one `$0`
            let all = missing
                .iter()
                .enumerate()
                .map(|(i, (_, body, _))| if i == 0 { body.clone() } else { body.replace("$0", "").replace("${0:type}", "") })
                .collect::<Vec<_>>()
                .join("\n\n");
            items.push(item("implement all missing members".to_owned(), all, format!("{} members", missing.len()), 0));
        }
        items
    }

    /// Module-path completion inside `use ...` (before any `{`).
    pub(crate) fn use_path_items(&self, offset: usize) -> Option<Vec<CompletionItem>> {
        let before = self.text.get(..offset)?;
        let line = &before[before.rfind('\n').map_or(0, |i| i + 1)..];
        let t = line.trim_start();
        let after_use = t
            .strip_prefix("use ")
            .or_else(|| t.strip_prefix("use.export "))
            .or_else(|| t.strip_prefix("use.syntax "))
            .or_else(|| line.split(":: use ").nth(1))?;
        let path = after_use.trim_start();
        if !path.bytes().all(|b| is_id(b) || b == b'.') {
            return None;
        }
        self.module_path_items(path)
    }

    /// Member completion inside a `use mod.{ ... | ... }` import list (single-line or multi-line).
    /// Offers only accessible members of `mod` not already listed, with no `additional_text_edits`
    /// so accepting an item never duplicates the `use` import.
    pub(crate) fn use_brace_items(&self, offset: usize) -> Option<Vec<CompletionItem>> {
        let before = self.text.get(..offset)?;
        let (open, bracket) = innermost_opener(before)?;
        if bracket != b'{' {
            return None;
        }
        let head = self.text.get(..open)?.trim_end();
        let line_start = head.rfind('\n').map_or(0, |i| i + 1);
        let line = head[line_start..].trim_start();
        let after_use = line
            .strip_prefix("use ")
            .or_else(|| line.strip_prefix("use.export "))
            .or_else(|| line.strip_prefix("use.syntax "))
            .or_else(|| line.split(":: use ").nth(1))?;
        let mod_path = after_use.trim().trim_end_matches('.');
        if mod_path.is_empty() || !mod_path.bytes().all(|b| is_id(b) || b == b'.') {
            return None;
        }
        // Collect already-imported names in this `{ ... }` (excluding the partial token at `offset`).
        let inside_before = &before[open + 1..];
        let mut already: Vec<&str> = Vec::new();
        let parts: Vec<&str> = inside_before.split(',').collect();
        for part in parts.iter().take(parts.len().saturating_sub(1)) {
            if let Some(name) = part.split_whitespace().next() {
                already.push(name);
            }
        }
        if let Some(rest_after) = self.text.get(offset..) {
            let close = rest_after.find('}').unwrap_or(rest_after.len());
            let after_slice = &rest_after[..close];
            for part in after_slice.split(',').skip(1) {
                if let Some(name) = part.split_whitespace().next() {
                    already.push(name);
                }
            }
        }
        let mut items = Vec::new();
        if let Some(file_id) = self.resolve_module_file(mod_path) {
            self.push_module_members(file_id, &mut items);
        }
        items.retain(|i| !already.iter().any(|&a| a == i.label));
        let mut seen = dark_lang_adt::map::FastSet::default();
        items.retain(|i| seen.insert(i.label.clone()));
        Some(items)
    }

    /// Resolves a module path (`std.core.option`, `.lib`, `..sibling`) to its `FileId`.
    fn resolve_module_file(&self, path: &str) -> Option<dark_lang_frontend::ids::FileId> {
        let session = &self.frontend.session;
        let sources = &session.sources;
        if let ResolvedLink::Module(f) = session.resolve_doc_link(self.file, None, path) {
            return Some(f);
        }
        let (pkg, target_mod) = if let Some(rel) = path.strip_prefix('.') {
            (sources.get(self.file).package, rel.trim_start_matches('.'))
        } else {
            let (first, rest) = path.split_once('.').unwrap_or((path, ""));
            (sources.package_named(first)?, rest)
        };
        sources
            .files_of(pkg)
            .into_iter()
            .find(|&f| sources.get(f).module == target_mod)
    }

    /// The compiler's own names: `@compiler(|)` bindings, `builtin.|` paths and `#ir.|`. They are read from the sources
    /// that use them (the compiler tree declares every one), so there is no list to keep.
    pub(crate) fn compiler_name_items(&self, offset: usize) -> Option<Vec<CompletionItem>> {
        let before = self.text.get(..offset)?;
        let line = &before[before.rfind('\n').map_or(0, |i| i + 1)..];
        let written = &line[line.trim_end_matches(|c: char| c.is_alphanumeric() || c == '_' || c == '.').len()..];
        let head = &line[..line.len() - written.len()];
        let item = |label: &str, kind: CompletionItemKind, detail: &str| CompletionItem {
            label: label.to_owned(),
            kind: Some(kind),
            detail: Some(detail.to_owned()),
            ..Default::default()
        };
        if head.ends_with('#') && written.starts_with("ir.") {
            return Some(vec![item("strict", CompletionItemKind::KEYWORD, "an #ir that takes nothing from the build")]);
        }
        let binding = head.ends_with("@compiler(");
        if !binding && !written.starts_with("builtin.") {
            return None;
        }
        // what has been typed up to its last `.`: the names that go on from there are offered, a segment at a time (all
        // of a binding's when nothing is typed yet)
        let dir = &written[..written.rfind('.').map_or(0, |i| i + 1)];
        let sources = &self.frontend.session.sources;
        let mut names = std::collections::BTreeSet::new();
        for package in sources.package_names() {
            let Some(package) = sources.package_named(&package) else { continue };
            for file in sources.files_of(package) {
                let text = sources.get(file).text.as_str();
                let (marker, keep) = if binding { ("@compiler(", 0) } else { ("builtin.", "builtin.".len()) };
                for (at, _) in text.match_indices(marker) {
                    let from = at + marker.len() - keep;
                    let name: String =
                        text[from..].chars().take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '.').collect();
                    let Some(rest) = name.strip_prefix(dir) else { continue };
                    let next = if dir.is_empty() { rest } else { rest.split('.').next().unwrap_or("") };
                    if !next.is_empty() {
                        names.insert(next.trim_end_matches('.').to_owned());
                    }
                }
            }
        }
        let detail = if binding { "compiler binding" } else { "compiler builtin" };
        Some(names.iter().map(|n| item(n, CompletionItemKind::PROPERTY, detail)).collect())
    }

    /// What can follow the last `.` of the written module path `path` (`std.core.`): its package's modules there.
    pub(crate) fn module_path_items(&self, path: &str) -> Option<Vec<CompletionItem>> {
        let session = &self.frontend.session;
        let sources = &session.sources;
        let module_item = |label: &str, detail: &str| CompletionItem {
            label: label.to_owned(),
            kind: Some(CompletionItemKind::MODULE),
            detail: Some(detail.to_owned()),
            ..Default::default()
        };
        let Some(dot) = path.rfind('.') else {
            // `use st|`: package names.
            return Some(sources.package_names().iter().map(|p| module_item(p, "package")).collect());
        };
        let dir = &path[..dot];
        let (pkg, prefix) = if let Some(rel) = dir.strip_prefix('.') {
            (sources.get(self.file).package, rel.trim_start_matches('.').to_owned())
        } else {
            let (first, rest) = dir.split_once('.').unwrap_or((dir, ""));
            (sources.package_named(first)?, rest.to_owned())
        };
        let mut seen = std::collections::BTreeSet::new();
        for f in sources.files_of(pkg) {
            let m = &sources.get(f).module;
            let seg = if prefix.is_empty() {
                m.split('.').next()
            } else {
                m.strip_prefix(&format!("{prefix}.")).and_then(|r| r.split('.').next())
            };
            if let Some(s) = seg.filter(|s| !s.is_empty()) {
                seen.insert(s.to_owned());
            }
        }
        (!seen.is_empty()).then(|| seen.iter().map(|s| module_item(s, "module")).collect())
    }

    /// Field names offered where a struct literal expects one: `P.{ | }`, `.{ x = 1, | }` with an expected type.
    pub(crate) fn struct_literal_field_items(&self, prefix_start: usize) -> Option<Vec<CompletionItem>> {
        let session = &self.frontend.session;
        let before = self.text.get(..prefix_start)?;
        let (open, bracket) = innermost_opener(before)?;
        if bracket != b'{' {
            return None;
        }
        let head = self.text[..open].trim_end();
        let inside = &before[open + 1..];
        // Name position: right after `{` or `,`, not while writing a value after `=`.
        let last_item = inside.rsplit(',').next().unwrap_or(inside);
        if last_item.contains('=') || last_item.contains('{') {
            return None;
        }
        let ty_head = head.strip_suffix('.')?;
        let entity = if trailing_path(ty_head).is_empty() {
            self.expected_entity_for_dot(head.len() - 1)?
        } else {
            self.entity_of_type_text(trailing_path(ty_head), open)?
        };
        let Some(Header::Record(h)) = session.entities.header(entity) else { return None };
        let used: Vec<&str> = inside
            .split(',')
            .filter_map(|part| part.split('=').next().map(str::trim))
            .collect();
        let items: Vec<CompletionItem> = h
            .fields
            .iter()
            .map(|f| (session.stores.identifiers().get(f.name), f.ty))
            .filter(|(name, _)| !used.contains(name))
            .map(|(name, ty)| CompletionItem {
                label: name.to_owned(),
                kind: Some(CompletionItemKind::FIELD),
                detail: self.type_name(ty),
                insert_text: Some(format!("{name} = ")),
                ..Default::default()
            })
            .collect();
        (!items.is_empty()).then_some(items)
    }

    /// Whether `offset` is inside a `//` comment or a string literal (outside any `{..}` interpolation).
    pub(crate) fn in_comment_or_string(&self, offset: usize) -> bool {
        let before = &self.text[..offset.min(self.text.len())];
        let line = &before[before.rfind('\n').map_or(0, |i| i + 1)..];
        let bytes = line.as_bytes();
        let (mut in_str, mut interp, mut i) = (false, 0i32, 0usize);
        while i < bytes.len() {
            match bytes[i] {
                b'\\' if in_str => i += 1,
                b'"' => {
                    in_str = !in_str;
                    interp = 0;
                }
                b'{' if in_str => interp += 1,
                b'}' if in_str && interp > 0 => interp -= 1,
                b'/' if !in_str && bytes.get(i + 1) == Some(&b'/') => return true,
                _ => {}
            }
            i += 1;
        }
        in_str && interp == 0
    }

    /// The function an initializer calls (`Self.new()`, `Type.make()`, `f()`, `value.method()`), when it resolves.
    pub(crate) fn callee_entity_of_init(&self, init: dark_lang_frontend::syntax::NodeId) -> Option<EntityId> {
        use dark_lang_frontend::syntax::NodeKind as K;
        let session = &self.frontend.session;
        let (tree, tokens) = self.tree_tokens_pub()?;
        if tree.kind(init) != K::Call {
            return None;
        }
        let callee = tree.nodes(init).next()?;
        let at = crate::frontend_doc::node_span(tokens, tree, callee).end();
        let owner = self.enclosing_entity_at_offset(at.saturating_sub(1));
        match tree.kind(callee) {
            K::Name => {
                let sp = crate::frontend_doc::node_span(tokens, tree, callee);
                self.resolve_path_entity(self.text.get(sp.start()..sp.end())?, owner)
            }
            K::Member => {
                let (base, name) = tree.nodes(callee).next().zip(tree.nodes(callee).nth(1))?;
                let nsp = crate::frontend_doc::node_span(tokens, tree, name);
                let name = self.text.get(nsp.start()..nsp.end())?;
                let base_end = crate::frontend_doc::node_span(tokens, tree, base).end();
                let base_text = trailing_path(self.text.get(..base_end)?.trim_end());
                let recv_ty = if base_text == "Self" {
                    // Inside `extend T { .. }`: `Self` is the extension's target.
                    let ext = session.entities.get(owner?).owner?;
                    match session.entities.header(ext) {
                        Some(Header::Extension { target, .. }) => *target,
                        _ => return None,
                    }
                } else if let Some(te) = self.type_named_by_receiver(base_end) {
                    session.entities.nominal_type(te, &session.types)
                } else {
                    self.expr_type_ending_at(base_end)?
                };
                self.method_named(recv_ty, name)
            }
            _ => None,
        }
    }

    /// How a local's initializer writes its type, when the checker only knows "decided per instance": a call's
    /// declared result (`new :: fn() -> Self` gives `Self`), a struct literal's type head (`Self.{ .. }`), or the
    /// same for another local the initializer names (`b := a`), looking through parentheses.
    pub(crate) fn declared_type_text_of_init(&self, init: dark_lang_frontend::syntax::NodeId) -> Option<String> {
        use dark_lang_frontend::check::side::Resolution;
        use dark_lang_frontend::syntax::NodeKind as K;
        let (tree, tokens) = self.tree_tokens_pub()?;
        match tree.kind(init) {
            K::Call => self.callee_result_text(init),
            K::Paren => tree.nodes(init).next().and_then(|c| self.declared_type_text_of_init(c)),
            K::StructLit => {
                let head = tree.nodes(init).next()?;
                let sp = crate::frontend_doc::node_span(tokens, tree, head);
                let text = self.text.get(sp.start()..sp.end())?.trim();
                (!text.is_empty() && text != ".").then(|| text.to_owned())
            }
            K::Name => {
                let side = self.frontend.session.sides.get(&self.file)?;
                let Resolution::Local(d) = side.res(init) else { return None };
                guarded(|| tree.nodes(d).nth(3).and_then(|i| self.declared_type_text_of_init(i)))
            }
            _ => None,
        }
    }

    /// The declared result type text of the function a call initializer invokes.
    fn callee_result_text(&self, init: dark_lang_frontend::syntax::NodeId) -> Option<String> {
        let f = self.callee_entity_of_init(init)?;
        let (_, proto) = self.entity_prototype(f)?;
        let ret = proto.rsplit_once("->")?.1;
        let ret = ret.split(" where ").next()?.split(" from(").next()?.trim();
        (!ret.is_empty()).then(|| ret.to_owned())
    }

    /// The nominal type an initializer produces, for locals the checker leaves "decided per instance": a call's
    /// declared result (`-> Self` is the callee's extension target), a struct literal's named type, another local, a
    /// field chain, or a parenthesized form of those.
    fn init_type(&self, init: dark_lang_frontend::syntax::NodeId) -> Option<TypeId> {
        use dark_lang_frontend::check::side::Resolution;
        use dark_lang_frontend::syntax::NodeKind as K;
        let session = &self.frontend.session;
        let (tree, tokens) = self.tree_tokens_pub()?;
        let nominal = |e: EntityId| session.entities.nominal_type(e, &session.types);
        match tree.kind(init) {
            K::Call => {
                let f = self.callee_entity_of_init(init)?;
                let ret = self.callee_result_text(init)?;
                let entity = if ret == "Self" {
                    let ext = session.entities.get(f).owner?;
                    match session.entities.header(ext) {
                        Some(Header::Extension { target, .. }) => self.nominal_entity(*target)?,
                        _ => return None,
                    }
                } else {
                    self.entity_of_type_text(&ret, self.text.len())?
                };
                Some(nominal(entity))
            }
            K::Paren => tree.nodes(init).next().and_then(|c| self.init_type(c)),
            K::StructLit => {
                let head = tree.nodes(init).next()?;
                let sp = crate::frontend_doc::node_span(tokens, tree, head);
                let text = self.text.get(sp.start()..sp.end())?.trim();
                let entity = if text == "Self" {
                    self.self_type_entity(sp.start())?
                } else {
                    self.entity_of_type_text(text, sp.start())?
                };
                Some(nominal(entity))
            }
            K::Name => {
                let side = self.frontend.session.sides.get(&self.file)?;
                match side.res(init) {
                    Resolution::Local(d) => guarded(|| self.decl_type_for_members(d)),
                    _ => None,
                }
            }
            // `a.b.c`: through the receiver's fields.
            K::Member => self.expr_type_ending_at(crate::frontend_doc::node_span(tokens, tree, init).end()),
            _ => None,
        }
    }

    /// A local's type for member lookup: the checker's, or (when it is "decided per instance") what its initializer's
    /// callee is declared to return.
    pub(crate) fn decl_type_for_members(&self, decl: dark_lang_frontend::syntax::NodeId) -> Option<TypeId> {
        use dark_lang_frontend::syntax::NodeKind as K;
        let session = &self.frontend.session;
        if let Some(t) = self.decl_type(decl)
            && !matches!(session.types.get(t), Type::Deferred | Type::Error)
        {
            return Some(t);
        }
        let (tree, _) = self.tree_tokens_pub()?;
        if tree.kind(decl) != K::Var {
            return None;
        }
        guarded(|| self.init_type(tree.nodes(decl).nth(3)?))
    }

    /// The nominal entity `Self` denotes at `offset`: the target of the enclosing `extend T { .. }`.
    pub(crate) fn self_type_entity(&self, offset: usize) -> Option<EntityId> {
        let session = &self.frontend.session;
        let mut cur = self.enclosing_entity_at_offset(offset)?;
        for _ in 0..4 {
            let ent = *session.entities.get(cur);
            if ent.kind == EntityKind::Extension {
                return match session.entities.header(cur) {
                    Some(Header::Extension { target, .. }) => self.nominal_entity(*target),
                    _ => None,
                };
            }
            cur = ent.owner?;
        }
        None
    }

    /// The enclosing `Trait` entity at `offset` (either directly inside `trait { ... }` or inside one of its members).
    pub(crate) fn enclosing_trait_entity(&self, offset: usize) -> Option<EntityId> {
        let session = &self.frontend.session;
        let mut cur = self.enclosing_entity_at_offset(offset)?;
        for _ in 0..4 {
            let ent = *session.entities.get(cur);
            if ent.kind == EntityKind::Trait {
                return Some(cur);
            }
            cur = ent.owner?;
        }
        None
    }

    /// The `Self` type name, offered inside `extend T { .. }` and `trait { .. }` bodies and signatures.
    pub(crate) fn self_type_item(&self, offset: usize) -> Option<CompletionItem> {
        let session = &self.frontend.session;
        if let Some(e) = self.self_type_entity(offset) {
            let name = session.stores.identifiers().get(session.entities.get(e).name?);
            return Some(CompletionItem {
                label: "Self".to_owned(),
                kind: Some(CompletionItemKind::CLASS),
                detail: Some(format!("the extended type, {name}")),
                ..Default::default()
            });
        }
        let tr = self.enclosing_trait_entity(offset)?;
        let name = session.stores.identifiers().get(session.entities.get(tr).name?);
        Some(CompletionItem {
            label: "Self".to_owned(),
            kind: Some(CompletionItemKind::CLASS),
            detail: Some(format!("implementing type of trait {name}")),
            ..Default::default()
        })
    }

    /// Generic parameters and associated types in scope from an enclosing `trait` or conforming `extend T: Tr`.
    pub(crate) fn trait_scope_items(&self, offset: usize) -> Vec<CompletionItem> {
        use dark_lang_frontend::types::traits::ReqKind;
        let session = &self.frontend.session;
        let Some(mut cur) = self.enclosing_entity_at_offset(offset) else {
            return Vec::new();
        };
        if !matches!(session.entities.get(cur).kind, EntityKind::Trait | EntityKind::Extension) {
            let Some(owner) = session.entities.get(cur).owner else {
                return Vec::new();
            };
            cur = owner;
        }
        let traits: Vec<EntityId> = match session.entities.header(cur) {
            Some(Header::Trait(_)) => vec![cur],
            Some(Header::Extension { traits, .. }) => traits
                .iter()
                .filter_map(|&written| match session.types.get(written) {
                    Type::Nominal { entity, .. } => Some(*entity),
                    _ => None,
                })
                .collect(),
            _ => return Vec::new(),
        };
        let mut out = Vec::new();
        for tr in traits {
            let Some(Header::Trait(h)) = session.entities.header(tr) else { continue };
            let trait_name = session
                .entities
                .get(tr)
                .name
                .map(|n| session.stores.identifiers().get(n).to_owned())
                .unwrap_or_default();
            for p in &h.params {
                let pname = session.stores.identifiers().get(p.name).to_owned();
                out.push(CompletionItem {
                    label: pname,
                    kind: Some(CompletionItemKind::TYPE_PARAMETER),
                    detail: Some(format!("parameter of trait {trait_name}")),
                    ..Default::default()
                });
            }
            for req in &h.required {
                if req.kind == ReqKind::AssocType {
                    let aname = session.stores.identifiers().get(req.name).to_owned();
                    out.push(CompletionItem {
                        label: aname,
                        kind: Some(CompletionItemKind::TYPE_PARAMETER),
                        detail: Some(format!("associated type of trait {trait_name}")),
                        ..Default::default()
                    });
                }
            }
        }
        out
    }

    /// Methods available on `self.` inside a defaulted method body of a `trait { ... }` (including supertraits).
    pub(crate) fn trait_self_member_items(&self, offset: usize) -> Vec<CompletionItem> {
        use dark_lang_frontend::types::traits::ReqKind;
        let session = &self.frontend.session;
        let Some(tr) = self.enclosing_trait_entity(offset) else {
            return Vec::new();
        };
        let Some(Header::Trait(h)) = session.entities.header(tr) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for req in h.required.iter().chain(h.provided_methods.iter()) {
            if req.kind != ReqKind::Method {
                continue;
            }
            let name = session.stores.identifiers().get(req.name).to_owned();
            if out.iter().any(|i: &CompletionItem| i.label == name) {
                continue;
            }
            let stub = dark_lang_frontend::types::traits::stub(session, req);
            let trait_name = session
                .entities
                .get(req.of)
                .name
                .map(|n| session.stores.identifiers().get(n).to_owned())
                .unwrap_or_default();
            out.push(CompletionItem {
                label: name,
                kind: Some(CompletionItemKind::METHOD),
                detail: Some(stub.trim().to_owned()),
                documentation: Some(lsp_types::Documentation::String(format!(
                    "Method of trait `{trait_name}`."
                ))),
                ..Default::default()
            });
        }
        out
    }

    /// Associated types and static functions available on `Self.` inside a `trait { ... }`.
    pub(crate) fn trait_self_type_member_items(&self, offset: usize) -> Vec<CompletionItem> {
        use dark_lang_frontend::types::traits::ReqKind;
        let session = &self.frontend.session;
        let Some(tr) = self.enclosing_trait_entity(offset) else {
            return Vec::new();
        };
        let Some(Header::Trait(h)) = session.entities.header(tr) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for req in h.required.iter().chain(h.provided_methods.iter()) {
            let kind = match req.kind {
                ReqKind::AssocType => CompletionItemKind::TYPE_PARAMETER,
                ReqKind::Function => CompletionItemKind::FUNCTION,
                ReqKind::Method => continue,
            };
            let name = session.stores.identifiers().get(req.name).to_owned();
            if out.iter().any(|i: &CompletionItem| i.label == name) {
                continue;
            }
            let stub = dark_lang_frontend::types::traits::stub(session, req);
            let trait_name = session
                .entities
                .get(req.of)
                .name
                .map(|n| session.stores.identifiers().get(n).to_owned())
                .unwrap_or_default();
            let doc = match req.kind {
                ReqKind::AssocType => format!("Associated type of trait `{trait_name}`."),
                ReqKind::Function => format!("Associated function of trait `{trait_name}`."),
                ReqKind::Method => unreachable!(),
            };
            out.push(CompletionItem {
                label: name,
                kind: Some(kind),
                detail: Some(stub.trim().to_owned()),
                documentation: Some(lsp_types::Documentation::String(doc)),
                ..Default::default()
            });
        }
        out
    }

    /// A method named after `recv.` under `offset`, found on the receiver's type: for calls the checker could not
    /// resolve (receiver "decided per instance"). Returns the method and the span of its name.
    pub(crate) fn method_at(&self, offset: usize) -> Option<(EntityId, dark_lang_diagnostics::span::Span)> {
        use dark_lang_frontend::check::side::Resolution;
        use dark_lang_frontend::syntax::{NodeId, NodeKind as K};
        let (tree, tokens) = self.tree_tokens_pub()?;
        let side = self.frontend.session.sides.get(&self.file)?;
        for i in 0..tree.len() {
            let n = NodeId::new(i as i32);
            if tree.kind(n) != K::Member {
                continue;
            }
            let (Some(recv), Some(name)) = (tree.nodes(n).next(), tree.nodes(n).nth(1)) else { continue };
            let tok = tree.token(name)?;
            let start = tokens.get_token_offset(tok) as usize;
            let text = tokens.get_token_text(tok);
            let sp = dark_lang_diagnostics::span::Span::new(start, start + text.len());
            if offset < sp.start() || offset > sp.end() {
                continue;
            }
            let recv_end = crate::frontend_doc::node_span(tokens, tree, recv).end();
            let ty = match side.contains(recv).then(|| side.res(recv)) {
                Some(Resolution::Local(d)) => self.decl_type_for_members(d),
                _ => None,
            }
            .or_else(|| self.expr_type_ending_at(recv_end))?;
            return self.method_named(ty, &text).map(|m| (m, sp));
        }
        None
    }
}

