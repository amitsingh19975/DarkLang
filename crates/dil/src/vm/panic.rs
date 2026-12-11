//! A panic's report: the message, the place it points at, and the parts of the source it marks (the labels), drawn the way a compile error is, above the
//! stack trace.
//!
//! ```text
//! panic: index 9 is out of bounds for size 4
//!     ├─[game.dk:42:3]
//!  42 |     board[row + 1] = piece
//!     ┆   ╰ 1 ╯^╰─ 2 ─╯^^^^^^^^^
//!     ├─1  has 4 elements
//!     ╰─2  this index is 9
//! ```

use std::fmt::Write as _;
use crate::parser::ir::template::Spec;
use std::cell::RefCell;

use crate::parser::ir::{source::SourcePosition, template::Arg};

/// A part of the source and what the report says about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PanicLabel {
    pub at: SourcePosition,
    pub text: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PanicReport {
    pub message: String,
    /// Where it happened (the whole expression), if the front end said.
    pub primary: Option<SourcePosition>,
    pub labels: Vec<PanicLabel>,
}

impl PanicReport {
    pub fn new(message: impl Into<String>) -> PanicReport {
        PanicReport {
            message: message.into(),
            ..Default::default()
        }
    }

    /// The report as text, without the stack: the message, then the source with its marks, drawn by the diagnostics crate as a compile error is.
    pub fn render(&self) -> String {
        use dark_lang_diagnostics::{
            basic::DiagnosticBuilderContext,
            consumer::{Consumer, StringConsumer},
            converter::LocationConverter,
            emitter::Emitter,
            location::Location,
            span::Span,
        };
        // the places the labels are, as the numbers the emitter is given
        struct Places<'a> {
            places: Vec<&'a SourcePosition>,
            /// The lines shown so far: a line with two marks is shown once.
            shown: std::cell::RefCell<Vec<(String, usize)>>,
        }
        impl LocationConverter for Places<'_> {
            type LocT = usize;
            fn convert(&self, at: usize, cx: &mut dyn DiagnosticBuilderContext) -> Option<Span> {
                let place = self.places.get(at)?;
                let key = (place.file.clone(), place.line);
                if !self.shown.borrow().contains(&key) {
                    self.shown.borrow_mut().push(key);
                    // (the line starts at column 0 of the space the spans are in: its text is not shifted by where the mark is)
                    cx.add_line(Location::plain(
                        &place.file,
                        place.line + 1,
                        0,
                        place.text.clone(),
                        0,
                    ));
                }
                Some(Span::from_size(place.col, place.len.max(1)))
            }
        }
        let places: Vec<&SourcePosition> = self
            .primary
            .iter()
            .chain(self.labels.iter().map(|l| &l.at))
            .collect();
        if places.is_empty() {
            return format!("panic: {}", self.message);
        }
        let output = StringConsumer::new();
        let consumer: std::sync::Arc<dyn Consumer> = output.clone();
        let converter = Places {
            places,
            shown: Default::default(),
        };
        let emitter = Emitter::new(&consumer, &converter);
        let first_label = usize::from(self.primary.is_some());
        let mut builder = emitter.panic(0, self.message.as_str());
        for (at, label) in self.labels.iter().enumerate() {
            builder = builder.note_at_loc(first_label + at, label.text.as_str());
        }
        match builder.emit() {
            Ok(()) => output.take().trim_end().to_owned(),
            Err(_) => format!("panic: {}", self.message),
        }
    }
}

/// The value of an operand as the message writes it, from what the VM holds and the type of the operand; `None` for a kind a message does not write.
pub fn arg_of(
    ctx: &crate::parser::ir::context::Context,
    module: &crate::parser::ir::module::Module,
    ty: crate::parser::ir::ids::TypeId,
    value: &super::Value,
) -> Option<Arg> {
    use crate::parser::ir::types::{FloatKind, Type};
    let kind = ctx.get_type(ty.base())?.clone();
    Some(match (kind, value) {
        (Type::Integer(1), super::Value::Int(n)) => Arg::Bool(*n & 1 != 0),
        (Type::Integer(bits), super::Value::Int(n)) => Arg::Int {
            value: *n as u64 as u128,
            bits,
        },
        (Type::Index, super::Value::Int(n)) => Arg::Int {
            value: *n as u64 as u128,
            bits: 64,
        },
        (Type::Integer(bits), super::Value::Wide(w)) => Arg::Int {
            value: w.to_u128_wrapping(),
            bits,
        },
        (Type::Ptr, super::Value::Int(n)) => Arg::Ptr(*n as u64),
        (Type::Float(FloatKind::F16), super::Value::Float(f)) => Arg::Half(*f),
        (Type::Float(FloatKind::BF16), super::Value::Float(f)) => Arg::BFloat(*f),
        (Type::Float(FloatKind::F80 | FloatKind::F128), super::Value::BigFloat(b)) => {
            Arg::Extended((**b).clone())
        }
        (Type::Float(FloatKind::F32), super::Value::Float(f)) => Arg::Float {
            value: *f,
            single: true,
        },
        (Type::Float(FloatKind::F64), super::Value::Float(f)) => Arg::Float {
            value: *f,
            single: false,
        },
        (
            Type::Struct {
                fields,
                ..
            },
            super::Value::Struct(values),
        ) if fields.len() == values.len() => {
            let mut parts = Vec::new();
            for (field, value) in fields.iter().zip(values.iter()) {
                parts.push((
                    module.get_string(field.name).to_owned(),
                    arg_of(ctx, module, field.ty, value)?,
                ));
            }
            Arg::Struct(parts)
        }
        (Type::Vector { elem, .. }, vector) => {
            let lanes = vector.lanes()?;
            let more = lanes.len().saturating_sub(SHOWN_LANES);
            let items = lanes
                .iter()
                .take(SHOWN_LANES)
                .map(|lane| arg_of(ctx, module, elem, lane))
                .collect::<Option<Vec<_>>>()?;
            Arg::List { items, more }
        }
        _ => return None,
    })
}

/// The report of the `cf.panic` or `cf.assert` `op`, given the values of the operands the templates take (`args`: one for each placeholder, a string being
/// one) and the operand count before them. The message and the labels are rendered here; the places come from the op's location and its capture table.
pub fn build_report(
    ctx: &crate::parser::ir::context::Context,
    module: &crate::parser::ir::module::Module,
    op: crate::parser::ir::ids::OpId,
    args: &[Arg],
) -> PanicReport {
    use crate::parser::ir::{attr::AttrValue, source::position_of, template::Template};
    let data = module.op(op);
    let strings = |key: &str| -> Vec<String> {
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs) else {
            return Vec::new();
        };
        let key = module.attr_key(key);
        let Some((_, value)) = items.iter().find(|(k, _)| *k == key) else {
            return Vec::new();
        };
        match ctx.get_attr(*value) {
            Some(AttrValue::Str(s, _)) => vec![module.get_string(*s).to_owned()],
            Some(AttrValue::List(values, _)) => values
                .iter()
                .filter_map(|v| {
                    if let AttrValue::Str(s, _) = v {
                        Some(module.get_string(*s).to_owned())
                    } else {
                        None
                    }
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    // the source text under a part of the source
    let capture = |name: &str| -> Option<String> {
        let loc = module.capture_span(data.loc, name)?;
        let place = position_of(ctx, module, loc)?;
        Some(place.text.chars().skip(place.col).take(place.len).collect())
    };
    let mut taken = 0;
    let mut render = |text: &str| -> String {
        let Ok(template) = Template::parse(text) else {
            return text.to_owned();
        };
        let count = template.value_specs().count();
        let mine = &args[taken.min(args.len())..(taken + count).min(args.len())];
        taken += count;
        template.render(mine, &capture)
    };
    let message = strings("msg").pop().map(|t| render(&t)).unwrap_or_default();
    let mut report = PanicReport::new(message);
    report.primary = module
        .capture_span(data.loc, "whole")
        .and_then(|l| position_of(ctx, module, l))
        .or_else(|| position_of(ctx, module, data.loc));
    for pair in strings("labels").chunks(2) {
        if let [part, text] = pair {
            let text = render(text);
            if let Some(at) = module
                .capture_span(data.loc, part)
                .and_then(|l| position_of(ctx, module, l))
            {
                report.labels.push(PanicLabel { at, text });
            }
        }
    }
    report
}

thread_local! {
    /// The report of the panic that is going out of the code this thread runs, until the failure is recorded with it.
    static PENDING: RefCell<Option<PanicReport>> = const { RefCell::new(None) };
}

/// Keeps `report` for the failure that is about to be recorded (see `backtrace::record`).
pub fn set_pending(report: PanicReport) {
    PENDING.with(|p| *p.borrow_mut() = Some(report));
}

/// The pending report of the failure with this `message`, left where it is (a debugger looks at it where the op failed; the failure is recorded after).
pub(super) fn peek_pending(message: &str) -> Option<PanicReport> {
    PENDING.with(|p| {
        p.borrow()
            .as_ref()
            .filter(|r| r.message == message)
            .cloned()
    })
}

/// The pending report, if it is the one of the failure with this `message` (a report left over from an error nobody recorded is not another failure's).
pub(super) fn take_pending(message: &str) -> Option<PanicReport> {
    PENDING.with(|p| {
        let mut p = p.borrow_mut();
        if p.as_ref().is_some_and(|r| r.message == message) {
            p.take()
        } else {
            p.take().filter(|_| false)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_runtime_of_a_native_program_is_plain_c() {
        // a Linux `cc` is gcc, which has no `__builtin_bit_cast`
        let runtime = aot_runtime("exit(101)");
        assert!(!runtime.contains("__builtin_bit_cast"), "{runtime}");
    }

    fn at(col: usize, len: usize) -> SourcePosition {
        SourcePosition {
            file: "game.dk".into(),
            line: 41,
            col,
            len,
            text: "  board[row + 1] = piece".into(),
        }
    }

    #[test]
    fn labels_are_drawn_by_the_diagnostics_renderer_under_the_line() {
        let report = PanicReport {
            message: "index 9 is out of bounds for size 4".into(),
            primary: Some(at(2, 22)),
            labels: vec![
                PanicLabel {
                    at: at(2, 5),
                    text: "has 4 elements".into(),
                },
                PanicLabel {
                    at: at(8, 7),
                    text: "this index is 9".into(),
                },
            ],
        };
        let text = report.render();
        assert!(
            text.contains("index 9 is out of bounds for size 4"),
            "{text}"
        );
        assert!(text.contains("game.dk:42:3"), "{text}");
        // the line is shown once, with both marks on it
        assert_eq!(text.matches("board[row + 1] = piece").count(), 1, "{text}");
        assert!(
            text.contains("has 4 elements") && text.contains("this index is 9"),
            "{text}"
        );
    }

    #[test]
    fn without_labels_the_place_is_marked() {
        let report = PanicReport {
            message: "boom".into(),
            primary: Some(at(2, 5)),
            labels: Vec::new(),
        };
        let text = report.render();
        assert!(
            text.contains("boom")
                && text.contains("game.dk:42:3")
                && text.contains("board[row + 1] = piece")
                && text.contains("^^^^^"),
            "{text}"
        );
    }

    #[test]
    fn without_a_place_it_is_the_message() {
        assert_eq!(PanicReport::new("boom").render(), "panic: boom");
    }
}

// MARK: Panics of native code

/// What a value of a message is, for the words native code passes: the VM knows the types of the operands of the op, native code only has their bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArgKind {
    Int {
        bits: u32,
    },
    /// An integer of 65 to 128 bits: two words, the low one first.
    Wide {
        bits: u32,
    },
    Bool,
    F16,
    BF16,
    F32,
    F64,
    /// An `f80`: two words (the significand, then the sign and exponent).
    F80,
    /// An `f128`: two words, the low one first.
    F128,
    Ptr,
    /// A pointer and a length (two words).
    Str,
    /// The first `shown` lanes of a vector of `total` (each `elem`, one after the other).
    Vector {
        shown: usize,
        total: usize,
        elem: Box<ArgKind>,
    },
    /// The fields of a struct, in the order they are declared.
    Struct {
        fields: Vec<(String, ArgKind)>,
    },
}

/// How many lanes of a vector a message shows (a panic is a short text).
pub const SHOWN_LANES: usize = 16;

impl ArgKind {
    /// How many words native code passes for it.
    pub fn words(&self) -> usize {
        match self {
            ArgKind::Wide { .. } | ArgKind::F80 | ArgKind::F128 | ArgKind::Str => 2,
            ArgKind::Vector { shown, elem, .. } => shown * elem.words(),
            ArgKind::Struct { fields } => fields.iter().map(|(_, k)| k.words()).sum(),
            _ => 1,
        }
    }

    /// The value `words` make, from the one at `at` (which moves past it).
    fn take(&self, words: &[u64], at: &mut usize, heap: Option<&super::heap::Heap>) -> Arg {
        let word = |i: usize| words.get(i).copied().unwrap_or(0);
        let first = *at;
        let arg = match self {
            ArgKind::Int { bits } => Arg::Int {
                value: u128::from(word(first)),
                bits: *bits,
            },
            ArgKind::Wide { bits } => Arg::Int {
                value: u128::from(word(first)) | (u128::from(word(first + 1)) << 64),
                bits: *bits,
            },
            ArgKind::Bool => Arg::Bool(word(first) & 1 != 0),
            ArgKind::F16 => Arg::Half(super::boxed::f16_from_bits(word(first) as u16)),
            ArgKind::BF16 => Arg::BFloat(f64::from(f32::from_bits((word(first) as u32) << 16))),
            ArgKind::F80 => {
                Arg::Extended(super::boxed::f80_from_bits(word(first), word(first + 1)))
            }
            ArgKind::F128 => Arg::Extended(super::boxed::f128_from_bits(
                u128::from(word(first)) | (u128::from(word(first + 1)) << 64),
            )),
            ArgKind::F32 => Arg::Float {
                value: f64::from_bits(word(first)),
                single: true,
            },
            ArgKind::F64 => Arg::Float {
                value: f64::from_bits(word(first)),
                single: false,
            },
            ArgKind::Ptr => Arg::Ptr(word(first)),
            ArgKind::Str => {
                let (pointer, length) = (word(first) as usize, word(first + 1) as usize);
                Arg::Str(heap.map_or_else(
                    || "<string>".to_owned(),
                    |h| h.read_message_string(pointer, length),
                ))
            }
            ArgKind::Vector { shown, total, elem } => {
                let mut cursor = first;
                let items = (0..*shown)
                    .map(|_| elem.take(words, &mut cursor, heap))
                    .collect();
                *at = cursor;
                return Arg::List {
                    items,
                    more: total - shown,
                };
            }
            ArgKind::Struct { fields } => {
                let mut cursor = first;
                let parts = fields
                    .iter()
                    .map(|(name, kind)| (name.clone(), kind.take(words, &mut cursor, heap)))
                    .collect();
                *at = cursor;
                return Arg::Struct(parts);
            }
        };
        *at = first + self.words();
        arg
    }
}

/// A `cf.panic` the JIT compiled: everything about it that is known without running (the templates, the places in the source), so that the code passes only a
/// number and the bits of its values.
pub struct PanicSite {
    pub msg: crate::parser::ir::template::Template,
    pub primary: Option<SourcePosition>,
    pub labels: Vec<(SourcePosition, crate::parser::ir::template::Template)>,
    /// The source text under each part of the source the templates name.
    pub captures: Vec<(String, String)>,
    /// One for each value of the message and then of each label, in order.
    pub kinds: Vec<ArgKind>,
    /// Where the frame of the trace is.
    pub place: super::heap::CheckSite,
}

impl PanicSite {
    /// Builds the report from the words the code passed.
    pub fn report(&self, words: &[u64], heap: Option<&super::heap::Heap>) -> PanicReport {
        let mut at = 0;
        let args: Vec<Arg> = self
            .kinds
            .iter()
            .map(|kind| kind.take(words, &mut at, heap))
            .collect();
        let capture = |name: &str| {
            self.captures
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, t)| t.clone())
        };
        let mut taken = 0;
        let mut render = |template: &crate::parser::ir::template::Template| {
            let count = template.value_specs().count();
            // (a string is one argument in `args`, two words in `words`)
            let mine = &args[taken.min(args.len())..(taken + count).min(args.len())];
            taken += count;
            template.render(mine, &capture)
        };
        let mut report = PanicReport::new(render(&self.msg));
        report.primary = self.primary.clone();
        for (place, template) in &self.labels {
            let text = render(template);
            report.labels.push(PanicLabel {
                at: place.clone(),
                text,
            });
        }
        report
    }
}

static SITES: std::sync::OnceLock<dark_lang_adt::map::AppendVec<std::sync::Arc<PanicSite>>> =
    std::sync::OnceLock::new();

/// Keeps a site and returns the number the compiled code passes for it.
pub fn register_panic(site: PanicSite) -> usize {
    SITES
        .get_or_init(Default::default)
        .push(std::sync::Arc::new(site))
}

/// `__internal_dark_panic(site, words, count)`: native code reached a `cf.panic`. `words` is an array of `count` 64-bit words on its stack: the bits of the
/// values of the message, in order (a wide integer is two, low first; a string a pointer and a length). It ends the code with the report.
pub unsafe extern "C" fn native_panic(site: u64, words: *const u64, count: u64) {
    // SAFETY: the code made the array with `count` words, and it is alive while it waits in this call
    let words: Vec<u64> = if words.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(words, count as usize) }.to_vec()
    };
    let found = SITES.get().and_then(|s| s.get(site as usize)).cloned();
    let Some(found) = found else {
        super::heap::trap("cf.panic reached", -1)
    };
    let report = super::heap::with_current_heap(|h| found.report(&words, Some(h)));
    super::heap::trap_report(
        report.unwrap_or_else(|| found.report(&words, None)),
        Some(found.place.clone()),
    )
}

/// The C of `__internal_dark_panic` for a program built ahead of time: the sites [`register_panic`] kept while it was
/// compiled, as tables, and the code that writes one with the words the program passes. The binary has no VM, so it
/// writes the message, where it was, and the labels the message does not already say. `ending` is the C that follows:
/// a program exits, a library aborts.
pub fn aot_runtime(ending: &str) -> String {
    let mut tables = String::new();
    let mut sites = Vec::new();
    for (number, (_, site)) in SITES.get_or_init(Default::default).iter().enumerate() {
        let parts = site.c_parts();
        let rows: String = parts.iter().map(CPart::row).collect();
        let _ = writeln!(tables, "static const struct dark_part dark_parts_{number}[] = {{\n{rows}}};");
        sites.push(format!("    {{ dark_parts_{number}, {} }},\n", parts.len()));
    }
    if sites.is_empty() {
        sites.push("    { 0, 0 },\n".to_owned());
    }
    format!(
        "{C_PRINTER_TYPES}{tables}static const struct dark_site dark_sites[] = {{\n{}}};\n{}",
        sites.concat(),
        C_PRINTER.replace("DARK_ENDING", ending)
    )
}

/// A piece of a message in C: text, or the value of some words.
enum CPart {
    Text(String),
    Value { kind: u8, bits: u32, spec: u8, word: usize },
}

impl CPart {
    fn row(&self) -> String {
        match self {
            CPart::Text(text) => format!("    {{ {}, 0, 0, 0, 0 }},\n", c_string(text)),
            CPart::Value { kind, bits, spec, word } => format!("    {{ 0, {kind}, {bits}, {spec}, {word} }},\n"),
        }
    }
}

fn c_string(text: &str) -> String {
    let mut out = String::from("\"");
    for byte in text.bytes() {
        match byte {
            b'"' | b'\\' => {
                out.push('\\');
                out.push(byte as char);
            }
            0x20..=0x7e if byte != b'?' => out.push(byte as char),
            // (three octal digits, so what follows is never read as part of the escape)
            _ => {
                let _ = write!(out, "\\{byte:03o}");
            }
        }
    }
    out.push('"');
    out
}

/// The value at word `at` (which moves past it) as pieces.
fn c_value(kind: &ArgKind, spec: Spec, at: &mut usize, out: &mut Vec<CPart>) {
    let spec_code = match spec {
        Spec::Unsigned => 1,
        Spec::Hex => 2,
        _ => 0,
    };
    let mut scalar = |code: u8, bits: u32, words: usize, out: &mut Vec<CPart>| {
        out.push(CPart::Value { kind: code, bits, spec: spec_code, word: *at });
        *at += words;
    };
    match kind {
        ArgKind::Int { bits } => scalar(0, *bits, 1, out),
        ArgKind::Bool => scalar(1, 1, 1, out),
        ArgKind::F32 => scalar(2, 32, 1, out),
        ArgKind::F64 => scalar(3, 64, 1, out),
        ArgKind::Ptr => scalar(4, 64, 1, out),
        ArgKind::Str => scalar(5, 0, 2, out),
        // (what C has no type for is written as its bits)
        ArgKind::Wide { .. } | ArgKind::F80 | ArgKind::F128 => scalar(6, 128, 2, out),
        ArgKind::F16 => scalar(7, 16, 1, out),
        ArgKind::BF16 => scalar(8, 16, 1, out),
        ArgKind::Vector { shown, total, elem } => {
            out.push(CPart::Text("[".into()));
            for lane in 0..*shown {
                if lane > 0 {
                    out.push(CPart::Text(", ".into()));
                }
                c_value(elem, spec, at, out);
            }
            if total > shown {
                out.push(CPart::Text(format!(", ... {} more", total - shown)));
            }
            out.push(CPart::Text("]".into()));
        }
        ArgKind::Struct { fields } => {
            out.push(CPart::Text("{ ".into()));
            for (i, (name, field)) in fields.iter().enumerate() {
                if i > 0 {
                    out.push(CPart::Text(", ".into()));
                }
                out.push(CPart::Text(format!("{name}: ")));
                c_value(field, spec, at, out);
            }
            out.push(CPart::Text(" }".into()));
        }
    }
}

impl PanicSite {
    fn c_parts(&self) -> Vec<CPart> {
        let capture = |name: &str| self.captures.iter().find(|(n, _)| n == name).map(|(_, t)| t.clone());
        let mut out = vec![CPart::Text("panic: ".into())];
        let mut kinds = self.kinds.iter();
        let mut at = 0;
        let mut add = |template: &crate::parser::ir::template::Template, shown: bool, out: &mut Vec<CPart>| {
            for piece in template.pieces_with(&capture) {
                let mut hidden = Vec::new();
                let out = if shown { &mut *out } else { &mut hidden };
                match piece {
                    Ok(text) => out.push(CPart::Text(text)),
                    Err(spec) => match kinds.next() {
                        Some(kind) => c_value(kind, spec, &mut at, out),
                        None => out.push(CPart::Text("{?}".into())),
                    },
                }
            }
        };
        add(&self.msg, true, &mut out);
        let place = match &self.primary {
            Some(p) => format!("\n  at {}:{}:{}", p.file, p.line + 1, p.col + 1),
            None => format!("\n  in {}", self.place.function),
        };
        out.push(CPart::Text(place));
        let said = self.msg.to_text();
        for (_, label) in &self.labels {
            let new = !said.contains(&label.to_text());
            if new {
                out.push(CPart::Text("\n  ".into()));
            }
            add(label, new, &mut out);
        }
        out.push(CPart::Text("\n".into()));
        out
    }
}

const C_PRINTER_TYPES: &str = r#"
struct dark_part { const char* text; uint8_t kind; uint32_t bits; uint8_t spec; uint32_t word; };
struct dark_site { const struct dark_part* parts; uint32_t count; };
"#;

const C_PRINTER: &str = r#"
static double dark_half(uint16_t h) {
    int e = (h >> 10) & 31;
    double m = h & 1023, v;
    if (e == 31) v = m ? __builtin_nan("") : __builtin_inf();
    else if (e == 0) v = m * 0x1p-24;
    else v = __builtin_ldexp(1.0 + m / 1024.0, e - 15);
    return (h >> 15) ? -v : v;
}

static void dark_float(double v, int single) {
    char text[40];
    /* the shortest digits that read back as the same number */
    for (int digits = 1; digits <= 17; digits++) {
        snprintf(text, sizeof text, "%.*g", digits, v);
        double back = strtod(text, 0);
        if (single ? (float)back == (float)v : back == v) break;
    }
    fputs(text, stderr);
    if (!__builtin_strpbrk(text, ".eni")) fputs(".0", stderr);
}

/* the bits of a number, read as one (clang's bit cast is not in the gcc a Linux `cc` is) */
static double dark_double_of(uint64_t w) { double d; __builtin_memcpy(&d, &w, sizeof d); return d; }
static float dark_float_of(uint32_t w) { float f; __builtin_memcpy(&f, &w, sizeof f); return f; }

static void dark_value(const struct dark_part* p, const uint64_t* words, uint64_t count) {
    uint64_t w = p->word < count ? words[p->word] : 0;
    uint64_t w1 = p->word + 1 < count ? words[p->word + 1] : 0;
    switch (p->kind) {
        case 0: {
            uint64_t v = p->bits >= 64 ? w : w & ((1ULL << p->bits) - 1);
            if (p->spec == 2) fprintf(stderr, "0x%llx", (unsigned long long)v);
            else if (p->spec == 1) fprintf(stderr, "%llu", (unsigned long long)v);
            else {
                if (p->bits < 64 && (v >> (p->bits - 1)) & 1) v |= ~0ULL << p->bits;
                fprintf(stderr, "%lld", (long long)v);
            }
            break;
        }
        case 1: fputs((w & 1) ? "true" : "false", stderr); break;
        case 2: dark_float(dark_double_of(w), 1); break;
        case 3: dark_float(dark_double_of(w), 0); break;
        case 4: fprintf(stderr, "0x%llx", (unsigned long long)w); break;
        case 5: if (w) fwrite((const void*)(uintptr_t)w, 1, (size_t)w1, stderr); break;
        case 6: fprintf(stderr, "0x%llx%016llx", (unsigned long long)w1, (unsigned long long)w); break;
        case 7: dark_float(dark_half((uint16_t)w), 1); break;
        case 8: dark_float(dark_float_of((uint32_t)w << 16), 1); break;
    }
}

void __internal_dark_panic(uint64_t site, const uint64_t* words, uint64_t count) {
    uint64_t sites = sizeof dark_sites / sizeof dark_sites[0];
    if (site < sites && dark_sites[site].count) {
        for (uint32_t i = 0; i < dark_sites[site].count; i++) {
            const struct dark_part* p = &dark_sites[site].parts[i];
            if (p->text) fputs(p->text, stderr);
            else dark_value(p, words, count);
        }
    } else {
        fputs("panic\n", stderr);
    }
    fflush(stderr);
    DARK_ENDING;
}
"#;

