//! Message templates: the text of a `cf.panic` or `cf.assert` message and of its labels, with the places that runtime values and parts of the source go.
//!
//! In IR text a template is a format string, `f"index {%i} of {%n:u}"`, whose placeholders hold real tokens (`%i` is a use of a value). The IR keeps the
//! template as pieces, written in one canonical text (the `msg` attribute), where the values are the placeholders without a name, taken in order:
//!
//! ```text
//! index {} of {:u}            two values: the first, and the second as unsigned
//! bad {:x} at {index:src}     a value in hex, and the source text under the part of the source called `index`
//! {{ and }}                   a brace each
//! ```
//!
//! This is the only formatter: the VM, native code and the messages of the memory checks all render through [`Template::render`], so the same text comes out
//! of each. A language that has formatting of its own lowers it to this (a front end can also build a template in memory with [`Template::new`] and
//! [`Template::text`], [`Template::value`], [`Template::capture`], and never write the text).

use std::fmt::Write;

/// How a value is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spec {
    /// By its type: integers as signed decimal (unsigned for a `uiN`), floats as the shortest text that reads back as the same number, `i1` as `true` or
    /// `false`, pointers in hex.
    Default,
    /// An integer as unsigned decimal.
    Unsigned,
    /// An integer or pointer in hex, with `0x`.
    Hex,
    /// An integer in binary, with `0b`.
    Binary,
    /// An integer in octal, with `0o`.
    Octal,
    /// A float in scientific notation (`1.5e0`).
    Exp,
    /// A string, given as a pointer and a length (two operands).
    Str,
}

impl Spec {
    fn text(self) -> &'static str {
        match self {
            Spec::Default => "",
            Spec::Unsigned => "u",
            Spec::Hex => "x",
            Spec::Binary => "b",
            Spec::Octal => "o",
            Spec::Exp => "e",
            Spec::Str => "str",
        }
    }

    /// How many operands the placeholder takes.
    pub fn operands(self) -> usize {
        if self == Spec::Str { 2 } else { 1 }
    }
}

/// One piece of a template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Piece {
    Text(String),
    /// The next value, written as `spec` says.
    Value(Spec),
    /// The source text under the part of the source called this (`{index:src}`).
    Capture(String),
}

/// What is wrong with a template's text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TemplateError {
    /// A `{` with no `}` to close it.
    Unclosed,
    /// A `}` that closes nothing (a brace in the text is written `}}`).
    Stray,
    /// A spec that is not one of `u`, `x`, `b`, `o`, `e`, `str`, `src`.
    UnknownSpec(String),
    /// A name with a spec other than `src`, or `src` with no name.
    BadPlaceholder(String),
}

impl std::fmt::Display for TemplateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TemplateError::Unclosed => write!(f, "a `{{` is never closed (write `{{{{` for a brace)"),
            TemplateError::Stray => write!(f, "a `}}` closes nothing (write `}}}}` for a brace)"),
            TemplateError::UnknownSpec(spec) => write!(f, "`{spec}` is not a format spec (the specs are `u`, `x`, `b`, `o`, `e`, `str` and `src`)"),
            TemplateError::BadPlaceholder(text) => write!(f, "`{{{text}}}` is not a placeholder (a value is `{{}}`, `{{:u}}`, `{{:x}}`, `{{:b}}`, `{{:o}}`, `{{:e}}` or `{{:str}}`, a part of the source `{{name:src}}`)"),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Template {
    pub pieces: Vec<Piece>,
}

impl Template {
    pub fn new() -> Template {
        Template::default()
    }

    /// Adds text (joined to the text before it).
    pub fn text(mut self, text: &str) -> Template {
        self.push_text(text);
        self
    }

    pub fn push_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        match self.pieces.last_mut() {
            Some(Piece::Text(last)) => last.push_str(text),
            _ => self.pieces.push(Piece::Text(text.to_owned())),
        }
    }

    pub fn value(mut self, spec: Spec) -> Template {
        self.pieces.push(Piece::Value(spec));
        self
    }

    pub fn capture(mut self, name: &str) -> Template {
        self.pieces.push(Piece::Capture(name.to_owned()));
        self
    }

    /// Reads the canonical text.
    pub fn parse(text: &str) -> Result<Template, TemplateError> {
        let mut template = Template::new();
        let mut literal = String::new();
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '{' if chars.peek() == Some(&'{') => {
                    chars.next();
                    literal.push('{');
                }
                '}' if chars.peek() == Some(&'}') => {
                    chars.next();
                    literal.push('}');
                }
                '}' => return Err(TemplateError::Stray),
                '{' => {
                    let mut inner = String::new();
                    loop {
                        match chars.next() {
                            Some('}') => break,
                            Some(c) => inner.push(c),
                            None => return Err(TemplateError::Unclosed),
                        }
                    }
                    template.push_text(&std::mem::take(&mut literal));
                    let (name, spec) = match inner.split_once(':') {
                        Some((name, spec)) => (name, Some(spec)),
                        None => (inner.as_str(), None),
                    };
                    template.pieces.push(match (name.is_empty(), spec) {
                        (true, None) => Piece::Value(Spec::Default),
                        (true, Some("u")) => Piece::Value(Spec::Unsigned),
                        (true, Some("x")) => Piece::Value(Spec::Hex),
                        (true, Some("b")) => Piece::Value(Spec::Binary),
                        (true, Some("o")) => Piece::Value(Spec::Octal),
                        (true, Some("e")) => Piece::Value(Spec::Exp),
                        (true, Some("str")) => Piece::Value(Spec::Str),
                        (true, Some("src")) => return Err(TemplateError::BadPlaceholder(inner)),
                        (true, Some(other)) => return Err(TemplateError::UnknownSpec(other.to_owned())),
                        (false, Some("src")) if name.chars().all(|c| c.is_alphanumeric() || c == '_') => Piece::Capture(name.to_owned()),
                        _ => return Err(TemplateError::BadPlaceholder(inner)),
                    });
                }
                c => literal.push(c),
            }
        }
        template.push_text(&literal);
        Ok(template)
    }

    /// The canonical text (what [`Template::parse`] reads).
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for piece in &self.pieces {
            match piece {
                Piece::Text(text) => {
                    for c in text.chars() {
                        match c {
                            '{' => out.push_str("{{"),
                            '}' => out.push_str("}}"),
                            c => out.push(c),
                        }
                    }
                }
                Piece::Value(spec) if *spec == Spec::Default => out.push_str("{}"),
                Piece::Value(spec) => {
                    let _ = write!(out, "{{:{}}}", spec.text());
                }
                Piece::Capture(name) => {
                    let _ = write!(out, "{{{name}:src}}");
                }
            }
        }
        out
    }

    /// The specs of the values, in order.
    pub fn value_specs(&self) -> impl Iterator<Item = Spec> + '_ {
        self.pieces.iter().filter_map(|p| match p {
            Piece::Value(spec) => Some(*spec),
            _ => None,
        })
    }

    /// How many operands the values take.
    pub fn operand_count(&self) -> usize {
        self.value_specs().map(Spec::operands).sum()
    }

    /// The names of the parts of the source the template mentions.
    pub fn captures(&self) -> impl Iterator<Item = &str> {
        self.pieces.iter().filter_map(|p| match p {
            Piece::Capture(name) => Some(name.as_str()),
            _ => None,
        })
    }

    /// Writes the template with its values: `args` are the values in order (a string is one argument), and `capture` gives the source text of a part.
    /// Nothing here fails: a value that is missing or of the wrong kind is written as what it is (`{?}`), so that a report never breaks on its own message.
    pub fn render(&self, args: &[Arg], capture: &dyn Fn(&str) -> Option<String>) -> String {
        let mut out = String::new();
        let mut next = args.iter();
        for piece in &self.pieces {
            match piece {
                Piece::Text(text) => out.push_str(text),
                Piece::Value(spec) => match next.next() {
                    Some(arg) => arg.write(*spec, &mut out),
                    None => out.push_str("{?}"),
                },
                Piece::Capture(name) => match capture(name) {
                    Some(text) => out.push_str(&text),
                    None => {
                        let _ = write!(out, "{{{name}:src}}");
                    }
                },
            }
        }
        out
    }
}

/// A value to put in a message, with what the IR knows of its type.
#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    /// An integer of `bits` bits (`value` holds them, zero extended); `signed` is `Some` for a type with a sign (`siN`, `uiN`), `None` for a plain `iN` (shown
    /// as signed).
    Int { value: u128, bits: u32, signed: Option<bool> },
    /// `i1`
    Bool(bool),
    /// An `f32` (`single`) or `f64`.
    Float { value: f64, single: bool },
    Ptr(u64),
    Str(String),
}

impl Arg {
    fn write(&self, spec: Spec, out: &mut String) {
        match (self, spec) {
            (Arg::Int { value, bits, signed }, Spec::Default | Spec::Unsigned | Spec::Hex | Spec::Binary | Spec::Octal) => {
                let bits = (*bits).clamp(1, 128);
                let value = if bits == 128 { *value } else { *value & ((1u128 << bits) - 1) };
                match spec {
                    Spec::Hex => {
                        let _ = write!(out, "{value:#x}");
                    }
                    Spec::Binary => {
                        let _ = write!(out, "{value:#b}");
                    }
                    Spec::Octal => {
                        let _ = write!(out, "{value:#o}");
                    }
                    Spec::Unsigned => {
                        let _ = write!(out, "{value}");
                    }
                    _ if *signed == Some(false) => {
                        let _ = write!(out, "{value}");
                    }
                    _ => {
                        // sign extended from its width
                        let negative = value >> (bits - 1) & 1 == 1;
                        let wide = if negative && bits < 128 { (value | (u128::MAX << bits)) as i128 } else { value as i128 };
                        let _ = write!(out, "{wide}");
                    }
                }
            }
            (Arg::Bool(b), Spec::Default) => out.push_str(if *b { "true" } else { "false" }),
            (Arg::Float { value, single }, Spec::Default) => {
                let _ = if *single { write!(out, "{:?}", *value as f32) } else { write!(out, "{value:?}") };
            }
            (Arg::Float { value, single }, Spec::Exp) => {
                let _ = if *single { write!(out, "{:e}", *value as f32) } else { write!(out, "{value:e}") };
            }
            (Arg::Ptr(address), Spec::Default | Spec::Hex) => {
                let _ = write!(out, "{address:#x}");
            }
            (Arg::Str(text), Spec::Str) => out.push_str(text),
            _ => out.push_str("{?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn the_text_form_reads_back_as_the_same_template() {
        for text in ["plain", "index {} of {:u}", "{:x} and {:str}", "{:b} {:o} {:e}", "at {index:src}!", "{{}} {{ {} }}"] {
            let template = Template::parse(text).unwrap();
            assert_eq!(template.to_text(), text);
            assert_eq!(Template::parse(&template.to_text()).unwrap(), template);
        }
    }

    #[test]
    fn a_template_can_be_built_in_memory() {
        let built = Template::new().text("index ").value(Spec::Default).text(" of ").value(Spec::Unsigned).text(" {").capture("array");
        assert_eq!(built.to_text(), "index {} of {:u} {{{array:src}");
        assert_eq!(Template::parse(&built.to_text()).unwrap(), built);
        assert_eq!(built.operand_count(), 2);
        assert_eq!(built.captures().collect::<Vec<_>>(), ["array"]);
    }

    #[test]
    fn bad_text_is_named() {
        assert_eq!(Template::parse("a {"), Err(TemplateError::Unclosed));
        assert_eq!(Template::parse("a { b"), Err(TemplateError::Unclosed));
        assert_eq!(Template::parse("a }"), Err(TemplateError::Stray));
        assert_eq!(Template::parse("{:q}"), Err(TemplateError::UnknownSpec("q".into())));
        assert_eq!(Template::parse("{name}"), Err(TemplateError::BadPlaceholder("name".into())));
        assert_eq!(Template::parse("{:src}"), Err(TemplateError::BadPlaceholder(":src".into())));
        assert_eq!(Template::parse("{a b:src}"), Err(TemplateError::BadPlaceholder("a b:src".into())));
    }

    #[test]
    fn integers_are_written_by_their_width_and_sign() {
        let int = |value, bits, signed| Arg::Int { value, bits, signed };
        let render = |arg: Arg, spec: &str| Template::parse(spec).unwrap().render(&[arg], &none);
        // an i8 with every bit set is -1, unless it is unsigned or asked for as unsigned
        assert_eq!(render(int(0xff, 8, None), "{}"), "-1");
        assert_eq!(render(int(0xff, 8, Some(false)), "{}"), "255");
        assert_eq!(render(int(0xff, 8, None), "{:u}"), "255");
        assert_eq!(render(int(0xff, 8, None), "{:x}"), "0xff");
        assert_eq!(render(int(9, 64, None), "{}"), "9");
        assert_eq!(render(int(u128::MAX, 128, None), "{}"), "-1");
        assert_eq!(render(int(u64::MAX as u128, 64, Some(true)), "{}"), "-1");
        assert_eq!(render(int(0x1ff, 8, None), "{:x}"), "0xff");
        assert_eq!(render(int(5, 8, None), "{:b}"), "0b101");
        assert_eq!(render(int(8, 32, None), "{:o}"), "0o10");
        // more than 64 bits
        assert_eq!(render(int((1u128 << 100) + 7, 128, None), "{}"), ((1u128 << 100) + 7).to_string());
        assert_eq!(render(int(u128::MAX >> 28, 100, Some(true)), "{}"), "-1");
    }

    #[test]
    fn the_other_kinds() {
        let render = |args: &[Arg], spec: &str| Template::parse(spec).unwrap().render(args, &none);
        assert_eq!(render(&[Arg::Bool(true), Arg::Bool(false)], "{} {}"), "true false");
        assert_eq!(render(&[Arg::Float { value: 1.0, single: false }], "{}"), "1.0");
        assert_eq!(render(&[Arg::Float { value: 0.1, single: true }], "{}"), "0.1");
        assert_eq!(render(&[Arg::Float { value: 1500.0, single: false }], "{:e}"), "1.5e3");
        assert_eq!(render(&[Arg::Ptr(0)], "{}"), "0x0");
        assert_eq!(render(&[Arg::Ptr(255)], "{:x}"), "0xff");
        assert_eq!(render(&[Arg::Str("hi".into())], "<{:str}>"), "<hi>");
    }

    #[test]
    fn rendering_never_fails() {
        let template = Template::parse("a {} b {:str} c {nope:src} d {}").unwrap();
        let text = template.render(&[Arg::Bool(true), Arg::Ptr(1)], &none);
        assert_eq!(text, "a true b {?} c {nope:src} d {?}");
        let found = |name: &str| (name == "index").then(|| "row + 1".to_owned());
        assert_eq!(Template::parse("{index:src}").unwrap().render(&[], &found), "row + 1");
    }
}
