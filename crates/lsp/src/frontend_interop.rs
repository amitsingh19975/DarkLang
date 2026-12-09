//! LSP support for foreign-language imports: `use @c(...)`, `@cpp`, `@objc`, `@swift`, `@python`, `@rust`.
//!
//! The compiler turns each import into a synthetic Dark module (`__c_import_N.dk`) that has no file on
//! disk. This module maps that module back to what the user wrote and to the real header: hover on the
//! alias / header string / option keys, "Defined in" lines, and go-to-definition into the C header.

use std::path::{Path, PathBuf};

use dark_lang_clang_import::{ClangLang, CImportSpec};
use dark_lang_diagnostics::span::Span;
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::syntax::{NodeId, NodeKind as K};
use dark_lang_frontend::units::entity::EntityKind;
use lsp_types::{
    CompletionItem, CompletionItemKind, Documentation, Hover, HoverContents, Location, MarkupContent, MarkupKind,
    Position, Range,
};

use crate::frontend_doc::{DkAnalysis, node_span};
use crate::workspace::{path_to_uri, uri_to_path};

fn lang_of(name: &str) -> Option<ClangLang> {
    Some(match name {
        "c" => ClangLang::C,
        "objc" => ClangLang::ObjC,
        "cpp" => ClangLang::Cpp,
        "swift" => ClangLang::Swift,
        "python" | "py" => ClangLang::Python,
        "rust" | "rs" => ClangLang::Rust,
        _ => return None,
    })
}

fn lang_label(l: ClangLang) -> &'static str {
    match l {
        ClangLang::C => "C",
        ClangLang::ObjC => "Objective-C",
        ClangLang::Cpp => "C++",
        ClangLang::Swift => "Swift",
        ClangLang::Python => "Python",
        ClangLang::Rust => "Rust",
    }
}

/// Documentation for the options accepted inside `@c(...)` and friends.
pub(crate) fn option_doc(key: &str) -> Option<&'static str> {
    Some(match key {
        "header" | "code" => "Inline header text pasted into the virtual translation unit (no file needed).",
        "include" | "inc" => "Extra `-I` include search directory (string or array). The importing file's folder is searched automatically.",
        "define" | "def" => "Extra `-D` preprocessor define, e.g. `\"FOO=1\"` (string or array).",
        "lib" | "library" => "Native library to link: a name (`\"z\"`, `\"m\"`) or a path to a `.dylib`/`.so`/`.dll`.",
        "safe" => "`true` marks every imported function safe; an array lists audited function names (original or stripped). Everything else stays `@unsafe`.",
        "strip" | "prefix" => "Identifier prefixes removed from imported names, e.g. `[\"vec2_\", \"VEC2_\"]`. Link symbols keep the original name.",
        "nullable" => "Map pointers `T*` to nullable `Option(Ptr(T))` using the null-pointer niche.",
        "namespace" | "ns" => "C++ namespaces whose members are promoted to top-level Dark names.",
        "instantiate" | "templates" | "template" => "C++ template instantiations to emit, e.g. `\"IntVec = std::vector<int>\"`.",
        "std" => "Language standard override, e.g. `\"c11\"`, `\"c++20\"`.",
        "exceptions" | "catch" => "C++: functions that may throw return `Result(T, str)` instead of aborting.",
        "framework" | "frameworks" => "macOS frameworks to include and link, e.g. `[\"Foundation\"]`.",
        "classes" | "class" | "protocols" | "protocol" => "Objective-C classes / protocols to import.",
        "module" | "mod" => "Swift module name.",
        _ => return None,
    })
}

/// Option keys valid for `lang` (used by completion).
pub(crate) fn option_keys(lang: ClangLang) -> Vec<&'static str> {
    let mut v = vec!["include", "define", "lib", "safe", "strip", "nullable", "header", "std"];
    match lang {
        ClangLang::Cpp => v.extend(["namespace", "instantiate", "exceptions"]),
        ClangLang::ObjC => v.extend(["framework", "classes"]),
        ClangLang::Swift => v.push("module"),
        _ => {}
    }
    v
}

fn is_comment_line(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with("//") || t.starts_with("/*") || t.starts_with('*')
}

fn find_word(line: &str, word: &str) -> Option<usize> {
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let bytes = line.as_bytes();
    let mut from = 0;
    while let Some(i) = line[from..].find(word) {
        let s = from + i;
        let e = s + word.len();
        if (s == 0 || !is_id(bytes[s - 1])) && (e >= bytes.len() || !is_id(bytes[e])) {
            return Some(s);
        }
        from = e;
    }
    None
}

impl DkAnalysis {
    /// The import specification behind a synthetic `__c_import_N` module.
    pub(crate) fn c_import_spec(&self, fid: FileId) -> Option<CImportSpec> {
        let imports = self.frontend.session.c_imports.lock().ok()?;
        imports.iter().find(|(_, f)| **f == fid).map(|(s, _)| s.clone())
    }

    fn own_dir(&self) -> Option<PathBuf> {
        uri_to_path(&self.uri)?.parent().map(Path::to_path_buf)
    }

    fn search_dirs(&self, spec: &CImportSpec) -> Vec<PathBuf> {
        let mut dirs = self.local_search_dirs(spec);
        if let Some(sys) = dark_lang_clang_import::detect_sysroot() {
            let sys = Path::new(sys);
            dirs.push(sys.join("usr/include"));
            dirs.push(sys.join("usr/include/c++/v1"));
            for f in &spec.frameworks {
                dirs.push(sys.join(format!("System/Library/Frameworks/{f}.framework/Headers")));
            }
        }
        for d in ["/usr/include", "/usr/local/include", "/opt/homebrew/include", "/usr/include/c++/v1"] {
            dirs.push(PathBuf::from(d));
        }
        dirs
    }

    /// `Foundation/NSString.h` -> `<sdk>/System/Library/Frameworks/Foundation.framework/Headers/NSString.h`.
    fn framework_header(name: &str) -> Option<PathBuf> {
        let (fw, rest) = name.split_once('/')?;
        let sys = dark_lang_clang_import::detect_sysroot()?;
        let p = Path::new(sys).join(format!("System/Library/Frameworks/{fw}.framework/Headers/{rest}"));
        p.is_file().then_some(p)
    }

    /// Project-side header directories: `include = ...`, the source's folder, registered defaults.
    fn local_search_dirs(&self, spec: &CImportSpec) -> Vec<PathBuf> {
        let own = self.own_dir();
        let mut dirs: Vec<PathBuf> = Vec::new();
        for d in &spec.include_dirs {
            let p = PathBuf::from(d);
            if p.is_absolute() {
                dirs.push(p);
            } else {
                if let Some(o) = &own {
                    // Walk up so a workspace-relative `include = "examples/..."` resolves from the file.
                    for anc in o.ancestors() {
                        dirs.push(anc.join(&p));
                    }
                }
                dirs.push(p);
            }
        }
        dirs.extend(own);
        dirs.extend(dark_lang_clang_import::default_search_dirs());
        dirs
    }

    /// The file a header name (`"vec2.h"`, `<zlib.h>`) denotes for `spec`.
    pub(crate) fn resolve_header(&self, spec: &CImportSpec, header: &str) -> Option<PathBuf> {
        let name = header.trim().trim_start_matches('<').trim_end_matches('>');
        let abs = Path::new(name);
        if abs.is_absolute() {
            return abs.is_file().then(|| abs.to_path_buf());
        }
        self.search_dirs(spec)
            .into_iter()
            .map(|d| d.join(name))
            .find(|p| p.is_file())
            .or_else(|| Self::framework_header(name))
            .and_then(|p| std::fs::canonicalize(p).ok())
    }

    /// Headers of the import plus (two levels of) the headers they include.
    fn header_closure(&self, spec: &CImportSpec) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = Vec::new();
        let mut queue: Vec<(PathBuf, u8)> = spec
            .headers
            .iter()
            .filter_map(|h| self.resolve_header(spec, h))
            .map(|p| (p, 0))
            .collect();
        let mut i = 0;
        while i < queue.len() && out.len() < 600 {
            let (p, depth) = queue[i].clone();
            i += 1;
            if out.contains(&p) {
                continue;
            }
            if depth < 2
                && let Ok(src) = std::fs::read_to_string(&p)
            {
                for line in src.lines() {
                    let Some(rest) = line.trim_start().strip_prefix('#') else { continue };
                    let rest = rest.trim_start();
                    let Some(inc) = rest.strip_prefix("include").or_else(|| rest.strip_prefix("import")) else { continue };
                    let inc = inc.trim();
                    let Some(name) = inc.get(1..inc.len().saturating_sub(1)) else { continue };
                    let local = p.parent().map(|d| d.join(name)).filter(|c| c.is_file());
                    if let Some(found) = local.or_else(|| self.resolve_header(spec, name)) {
                        queue.push((found, depth + 1));
                    }
                }
            }
            out.push(p);
        }
        out
    }

    /// `*Defined in …*` footer for entities of a synthetic import module.
    pub(crate) fn interop_defined_in(&self, fid: FileId) -> Option<String> {
        let spec = self.c_import_spec(fid)?;
        let what = spec
            .headers
            .first()
            .map(|h| format!("`{h}`"))
            .unwrap_or_else(|| "inline header".to_owned());
        Some(format!("*Imported from {what} via `use @{}`*", lang_attr(spec.lang)))
    }

    /// Hover markdown for the alias (`c :: use @c("stdio.h")`) of an import module.
    pub(crate) fn render_interop_module(&self, fid: FileId) -> Option<String> {
        let spec = self.c_import_spec(fid)?;
        let session = &self.frontend.session;
        let mut args: Vec<String> = spec.headers.iter().map(|h| format!("{h:?}")).collect();
        if spec.inline_header.is_some() {
            args.push("header = \"…\"".into());
        }
        if let Some(l) = &spec.library {
            args.push(format!("lib = {l:?}"));
        }
        if !spec.strip_prefixes.is_empty() {
            args.push(format!("strip = {:?}", spec.strip_prefixes));
        }
        if spec.safe_all {
            args.push("safe = true".into());
        } else if !spec.safe_fns.is_empty() {
            args.push(format!("safe = {:?}", spec.safe_fns));
        }
        let mut md = format!(
            "```dark\nuse @{}({})\n```\n\n**{} import**",
            lang_attr(spec.lang),
            args.join(", "),
            lang_label(spec.lang)
        );
        let (mut funcs, mut types, mut consts) = (0, 0, 0);
        for raw in 0..session.entities.len() {
            let e = *session.entities.get(EntityId::new(raw as i32));
            if e.file != fid || e.name.is_none() {
                continue;
            }
            match e.kind {
                EntityKind::Function(_) => funcs += 1,
                EntityKind::Struct | EntityKind::Enum | EntityKind::Union | EntityKind::Trait => types += 1,
                EntityKind::Constant | EntityKind::Variable => consts += 1,
                _ => {}
            }
        }
        md.push_str(&format!(" — {funcs} functions, {types} types, {consts} constants"));
        for h in &spec.headers {
            match self.resolve_header(&spec, h) {
                Some(p) => md.push_str(&format!("\n- `{h}` → `{}`", p.display())),
                None => md.push_str(&format!("\n- `{h}` → *not found on the include path*")),
            }
        }
        if let Some(l) = &spec.library {
            md.push_str(&format!("\n- links `{l}`"));
        }
        md.push_str("\n\nUnsafe by default: only functions listed in `safe = [...]` are callable outside `unsafe`.");
        Some(md)
    }

    /// The header location of an entity of a synthetic import module (searching for its C name).
    pub(crate) fn interop_location_for_entity(&self, eid: EntityId) -> Option<Location> {
        let session = &self.frontend.session;
        let ent = *session.entities.get(eid);
        let spec = self.c_import_spec(ent.file)?;
        let src = session.sources.get(ent.file).text.source();
        let tokens = session.sources.get(ent.file).lexed.get()?;
        let tree = session.sources.get(ent.file).tree.get()?;
        let sp = crate::frontend_doc::entity_name_span(tokens, tree, ent.node);
        let dark_name = src.get(sp.start()..sp.end())?.to_owned();
        let decl = crate::frontend_doc::node_text(tokens, tree, ent.node);

        // `instantiate = ["IntVec = std::vector<int>"]`: the alias is declared by that string in the import.
        if spec.instantiations.iter().any(|i| i.split('=').next().is_some_and(|n| n.trim() == dark_name)) {
            let line = spec.instantiations.iter().find(|i| i.split('=').next().is_some_and(|n| n.trim() == dark_name))?;
            if let Some(at) = self.text.find(line.as_str()) {
                return Some(Location {
                    uri: self.uri.clone(),
                    range: self.line_index.range(&self.text, Span::new(at, at + line.len())),
                });
            }
        }
        // Candidate C names: the `@extern(name = "...")` link name, then stripped prefixes restored.
        let mut cands: Vec<String> = Vec::new();
        if let Some(i) = decl.find("name = \"") {
            let rest = &decl[i + 8..];
            if let Some(j) = rest.find('"') {
                cands.push(rest[..j].trim_start_matches("__dark_c_inline_").to_owned());
            }
        }
        for p in &spec.strip_prefixes {
            cands.push(format!("{p}{dark_name}"));
        }
        cands.push(dark_name);
        // Functions without `@extern` (`cstr`, `null`, `fromCStr`, ...) are helpers the importer wrote itself:
        // they have no foreign declaration, so show the generated Dark binding instead.
        // (Python / Rust / Swift wrappers are plain functions of the foreign source, so only C-family imports apply.)
        let is_helper = matches!(ent.kind, EntityKind::Function(_))
            && !decl.contains("@extern")
            && matches!(spec.lang, ClangLang::C | ClangLang::Cpp | ClangLang::ObjC);
        if !is_helper && let Some(loc) = self.find_in_headers(&spec, &cands) {
            return Some(loc);
        }
        self.interop_generated_location(eid, &spec)
    }

    /// Where the generated bindings of an import are written: `<project>/.dark/interop/` (the nearest
    /// ancestor holding `.dark` or `.git`, else the source's folder).
    fn generated_dir(&self) -> Option<PathBuf> {
        Some(self.project_dark_dir()?.join("interop"))
    }

    /// `<project>/.dark`: the nearest ancestor of the open file holding `.dark` or `.git`, else its folder.
    pub(crate) fn project_dark_dir(&self) -> Option<PathBuf> {
        let own = self.own_dir()?;
        let root = own
            .ancestors()
            .find(|a| a.join(".dark").is_dir() || a.join(".git").exists())
            .unwrap_or(&own);
        Some(root.join(".dark"))
    }

    /// Writes the generated Dark module of an import to `.dark/interop/<lang>_<header>_<hash>.dk` (once;
    /// rewritten only when the content changed) so go-to-definition has a real file to open.
    fn generated_file(&self, fid: FileId, spec: &CImportSpec) -> Option<PathBuf> {
        use std::hash::{Hash, Hasher};
        let dir = self.generated_dir()?;
        std::fs::create_dir_all(&dir).ok()?;
        // The folder lists generated files only: keep them out of version control wherever it lives.
        let ignore = dir.join(".gitignore");
        if !ignore.exists() {
            let _ = std::fs::write(&ignore, "*\n");
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        spec.hash(&mut h);
        let stem = spec
            .headers
            .first()
            .and_then(|s| Path::new(s.trim_matches(['<', '>'])).file_stem())
            .map_or_else(|| "inline".to_owned(), |s| s.to_string_lossy().into_owned());
        let path = dir.join(format!("{}_{stem}_{:08x}.dk", lang_attr(spec.lang), h.finish() as u32));
        let content = format!(
            "{}{}",
            generated_banner(spec.lang),
            self.frontend.session.sources.get(fid).text.source()
        );
        if std::fs::read_to_string(&path).ok().as_deref() != Some(content.as_str()) {
            std::fs::write(&path, &content).ok()?;
        }
        Some(path)
    }

    /// The entity's declaration inside the generated bindings file.
    fn interop_generated_location(&self, eid: EntityId, spec: &CImportSpec) -> Option<Location> {
        let session = &self.frontend.session;
        let ent = *session.entities.get(eid);
        let path = self.generated_file(ent.file, spec)?;
        let tokens = session.sources.get(ent.file).lexed.get()?;
        let tree = session.sources.get(ent.file).tree.get()?;
        let sp = crate::frontend_doc::entity_name_span(tokens, tree, ent.node);
        let banner = generated_banner(spec.lang);
        let src = session.sources.get(ent.file).text.source();
        let li = crate::document::LineIndex::new(src);
        let mut range = li.range(src, sp);
        let extra = banner.matches('\n').count() as u32;
        range.start.line += extra;
        range.end.line += extra;
        Some(Location { uri: path_to_uri(&path)?, range })
    }

    fn find_in_headers(&self, spec: &CImportSpec, cands: &[String]) -> Option<Location> {
        let files = self.header_closure(spec);
        // Real definitions (`@interface NSString`) beat declaration-like lines, which beat any mention.
        for level in [0u8, 1, 2] {
            for cand in cands {
                for path in &files {
                    let Ok(text) = std::fs::read_to_string(path) else { continue };
                    for (ln, line) in text.lines().enumerate() {
                        if is_comment_line(line) {
                            continue;
                        }
                        let Some(col) = find_word(line, cand) else { continue };
                        let t = line.trim_start();
                        let decl_like = t.starts_with(&format!("#define {cand}"))
                            || line[col + cand.len()..].trim_start().starts_with('(')
                            || ["struct", "enum", "union", "typedef", "class", "namespace", "@interface", "@protocol", "def", "fn", "func", "pub", "extern"]
                                .iter()
                                .any(|k| t.starts_with(k) || line[..col].trim_end().ends_with(k))
                            || line[col + cand.len()..].trim_start().starts_with([';', '{']);
                        // `@interface NSString (Extras)` is a category, not the class itself.
                        let is_category = t.starts_with("@interface") && line[col + cand.len()..].trim_start().starts_with('(');
                        let definition = (!is_category && t.starts_with(&format!("@interface {cand}")))
                            || t.starts_with(&format!("@protocol {cand}"))
                            || t.starts_with(&format!("class {cand}"))
                            || t.starts_with(&format!("struct {cand}"));
                        if (level == 0 && !definition) || (level == 1 && !decl_like) {
                            continue;
                        }
                        let uri = path_to_uri(path)?;
                        let range = Range {
                            start: Position::new(ln as u32, col as u32),
                            end: Position::new(ln as u32, (col + cand.len()) as u32),
                        };
                        return Some(Location { uri, range });
                    }
                }
            }
        }
        None
    }

    /// First header of an import (for go-to-definition on the alias).
    pub(crate) fn interop_module_location(&self, fid: FileId) -> Option<Location> {
        let spec = self.c_import_spec(fid)?;
        let path = spec.headers.iter().find_map(|h| self.resolve_header(&spec, h))?;
        Some(Location {
            uri: path_to_uri(&path)?,
            range: Range::default(),
        })
    }

    /// The `@lang(...)` import attribute under `offset`: its language, spec parts and what was hit.
    fn interop_attr_at(&self, offset: usize) -> Option<InteropHit> {
        let session = &self.frontend.session;
        let src = session.sources.get(self.file);
        let (tree, tokens) = (src.tree.get()?, src.lexed.get()?);
        for i in 0..tree.len() {
            let attr = NodeId::new(i as i32);
            if tree.kind(attr) != K::Attr {
                continue;
            }
            let whole = node_span(tokens, tree, attr);
            if offset < whole.start() || offset > whole.end() {
                continue;
            }
            let mut parts = tree.nodes(attr);
            let name = parts.next()?;
            let tok = tree.token(name)?;
            let lang = lang_of(&tokens.get_token_text(tok))?;
            let name_sp = node_span(tokens, tree, name);
            if offset >= name_sp.start() && offset <= name_sp.end() {
                return Some(InteropHit::Lang(lang));
            }
            for arg in parts {
                let asp = node_span(tokens, tree, arg);
                if offset < asp.start() || offset > asp.end() {
                    continue;
                }
                match tree.kind(arg) {
                    K::Str => return Some(InteropHit::Header(lang, asp)),
                    K::NamedArg => {
                        let key = tree.child(arg, 0);
                        let ksp = node_span(tokens, tree, key);
                        if offset >= ksp.start() && offset <= ksp.end() {
                            return Some(InteropHit::Key(self.text[ksp.start()..ksp.end()].to_owned(), ksp));
                        }
                        let val = tree.child(arg, 1);
                        let vsp = node_span(tokens, tree, val);
                        let key_text = self.text[ksp.start()..ksp.end()].to_owned();
                        if tree.kind(val) == K::Str && offset >= vsp.start() && offset <= vsp.end() {
                            return Some(InteropHit::KeyValue(lang, key_text, vsp));
                        }
                        return Some(InteropHit::Key(key_text, ksp));
                    }
                    _ => {}
                }
            }
            return Some(InteropHit::Lang(lang));
        }
        None
    }

    /// The spec of the import written at `offset` (matched by language and the header strings used there).
    fn spec_for_attr(&self, lang: ClangLang, attr_text: &str) -> Option<CImportSpec> {
        let imports = self.frontend.session.c_imports.lock().ok()?;
        imports
            .keys()
            .filter(|s| s.lang == lang)
            .find(|s| s.headers.iter().all(|h| attr_text.contains(h.as_str())))
            .cloned()
    }

    fn attr_text_around(&self, span: Span) -> String {
        let start = self.text[..span.start()].rfind('@').unwrap_or(span.start());
        let end = self.text[span.end()..]
            .find(")\n")
            .or_else(|| self.text[span.end()..].find(')'))
            .map_or(self.text.len(), |e| span.end() + e);
        self.text[start..end].to_owned()
    }

    fn strip_quotes(s: &str) -> &str {
        s.trim().trim_matches('"')
    }

    pub(crate) fn interop_hover(&self, offset: usize) -> Option<Hover> {
        let hit = self.interop_attr_at(offset)?;
        let (md, span) = match hit {
            InteropHit::Lang(l) => (
                format!(
                    "```dark\n@{}(\"header\", ...)\n```\n\n**{} interop import.** Generates Dark bindings (`@repr(c)` structs, enums, `@extern` functions, constants and macros) from the header at compile time. Use as `name :: use @{}(...)`.",
                    lang_attr(l),
                    lang_label(l),
                    lang_attr(l)
                ),
                None,
            ),
            InteropHit::Key(k, sp) => (
                format!("```dark\n{k} = ...\n```\n\n{}", option_doc(&k)?),
                Some(sp),
            ),
            InteropHit::Header(l, sp) => {
                let ctx = self.attr_text_around(sp);
                let name = Self::strip_quotes(&self.text[sp.start()..sp.end()]).to_owned();
                let spec = self.spec_for_attr(l, &ctx).unwrap_or(CImportSpec { lang: l, ..Default::default() });
                let body = match self.resolve_header(&spec, &name) {
                    Some(p) => format!("`{}`", p.display()),
                    None => "*not found on the include path*".to_owned(),
                };
                (format!("```c\n#include \"{name}\"\n```\n\nResolves to {body}"), Some(sp))
            }
            InteropHit::KeyValue(l, key, sp) => {
                let name = Self::strip_quotes(&self.text[sp.start()..sp.end()]).to_owned();
                let ctx = self.attr_text_around(sp);
                let spec = self.spec_for_attr(l, &ctx).unwrap_or(CImportSpec { lang: l, ..Default::default() });
                let extra = match key.as_str() {
                    "include" | "inc" => {
                        let found = self.search_dirs(&spec).into_iter().find(|d| d.ends_with(&name) && d.is_dir());
                        found.map(|d| format!("\n\nDirectory: `{}`", d.display()))
                    }
                    "lib" | "library" => {
                        let p = self.search_dirs(&spec).into_iter().map(|d| d.join(&name)).find(|p| p.is_file());
                        Some(match p {
                            Some(p) => format!("\n\nLibrary file: `{}`", p.display()),
                            None => "\n\nLinked by name through the system linker (no file found next to the source).".to_owned(),
                        })
                    }
                    _ => None,
                };
                (
                    format!("```dark\n{key} = {name:?}\n```\n\n{}{}", option_doc(&key).unwrap_or(""), extra.unwrap_or_default()),
                    Some(sp),
                )
            }
        };
        let span = span.unwrap_or_else(|| Span::new(offset, offset));
        Some(Hover {
            contents: HoverContents::Markup(MarkupContent { kind: MarkupKind::Markdown, value: md }),
            range: Some(self.line_index.range(&self.text, span)),
        })
    }

    /// Completion inside `@c(...)`: header file names in string position, option keys elsewhere.
    pub(crate) fn interop_completion(&self, offset: usize) -> Option<Vec<CompletionItem>> {
        let before = self.text.get(..offset)?;
        // The innermost still-open `@lang(` before the cursor.
        let (start, lang) = ["c", "cpp", "objc", "swift", "python", "py", "rust", "rs"]
            .iter()
            .filter_map(|n| {
                let pat = format!("@{n}(");
                before.rfind(&pat).map(|i| (i, *n))
            })
            .max_by_key(|(i, _)| *i)?;
        let args = &before[start + lang.len() + 2..];
        let (mut depth, mut in_str) = (1i32, false);
        for ch in args.chars() {
            match ch {
                '"' => in_str = !in_str,
                '(' | '[' if !in_str => depth += 1,
                ')' | ']' if !in_str => depth -= 1,
                _ => {}
            }
        }
        if depth <= 0 {
            return None;
        }
        let lang = lang_of(lang)?;
        if in_str {
            let q = args.rfind('"')?;
            let head = args[..q].trim_end();
            // `key = "|` completes values; a bare string is a header name.
            let key = head
                .strip_suffix('=')
                .map(|h| h.trim_end().rsplit(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or(""));
            if key.is_some() {
                return None;
            }
            let mut spec = CImportSpec { lang, ..Default::default() };
            let mut rest = args;
            while let Some(i) = rest.find("include = \"") {
                rest = &rest[i + 11..];
                if let Some(j) = rest.find('"') {
                    spec.include_dirs.push(rest[..j].to_owned());
                }
            }
            let mut seen = std::collections::BTreeSet::new();
            for dir in self.local_search_dirs(&spec) {
                let Ok(rd) = std::fs::read_dir(&dir) else { continue };
                for e in rd.flatten() {
                    let n = e.file_name().to_string_lossy().into_owned();
                    if matches!(
                        Path::new(&n).extension().and_then(|x| x.to_str()),
                        Some("h" | "hpp" | "hh" | "hxx" | "m" | "swift" | "py" | "rs")
                    ) {
                        seen.insert(n);
                    }
                }
            }
            let mut common: Vec<&str> = match lang {
                ClangLang::C | ClangLang::ObjC => vec!["stdio.h", "stdlib.h", "string.h", "math.h", "stdint.h", "zlib.h", "sqlite3.h", "unistd.h"],
                ClangLang::Cpp => vec!["vector", "string", "map", "algorithm", "cmath", "memory"],
                _ => Vec::new(),
            };
            common.retain(|c| !seen.contains(*c));
            let local: Vec<String> = seen.into_iter().collect();
            return Some(
                local
                    .iter()
                    .map(|n| (n.as_str(), "header next to the source / on the include path"))
                    .chain(common.into_iter().map(|n| (n, "system header")))
                    .map(|(n, d)| CompletionItem {
                        label: n.to_owned(),
                        kind: Some(CompletionItemKind::FILE),
                        detail: Some(d.to_owned()),
                        ..Default::default()
                    })
                    .collect(),
            );
        }
        // Not in a string: after `,` / `(` offer option keys (those not yet used).
        let word_start = args.rfind(|c: char| !(c.is_alphanumeric() || c == '_')).map_or(0, |i| i + 1);
        let prev = args[..word_start].trim_end().chars().last();
        if !matches!(prev, Some(',' | '(') | None) {
            return None;
        }
        Some(
            option_keys(lang)
                .into_iter()
                .filter(|k| !args.contains(&format!("{k} =")))
                .map(|k| CompletionItem {
                    label: k.to_owned(),
                    kind: Some(CompletionItemKind::PROPERTY),
                    insert_text: Some(format!("{k} = ")),
                    documentation: option_doc(k).map(|d| {
                        Documentation::MarkupContent(MarkupContent { kind: MarkupKind::Markdown, value: d.to_owned() })
                    }),
                    ..Default::default()
                })
                .collect(),
        )
    }

    /// Go-to-definition on a header string inside `@c("...")`.
    pub(crate) fn interop_definition(&self, offset: usize) -> Option<Location> {
        let InteropHit::Header(l, sp) = self.interop_attr_at(offset)? else {
            return None;
        };
        let name = Self::strip_quotes(&self.text[sp.start()..sp.end()]).to_owned();
        let spec = self
            .spec_for_attr(l, &self.attr_text_around(sp))
            .unwrap_or(CImportSpec { lang: l, ..Default::default() });
        let path = self.resolve_header(&spec, &name)?;
        Some(Location { uri: path_to_uri(&path)?, range: Range::default() })
    }
}

enum InteropHit {
    Lang(ClangLang),
    Header(ClangLang, Span),
    Key(String, Span),
    KeyValue(ClangLang, String, Span),
}

fn lang_attr(l: ClangLang) -> &'static str {
    match l {
        ClangLang::C => "c",
        ClangLang::ObjC => "objc",
        ClangLang::Cpp => "cpp",
        ClangLang::Swift => "swift",
        ClangLang::Python => "python",
        ClangLang::Rust => "rust",
    }
}

/// First lines of every generated bindings file (go-to-definition lines are shifted by its length).
fn generated_banner(lang: ClangLang) -> String {
    format!(
        "//! Generated by `use @{}(...)`. Read-only view of the bindings the compiler derives; edits are overwritten.\n\n",
        lang_attr(lang)
    )
}
