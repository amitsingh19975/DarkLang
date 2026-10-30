//! The compiled form of an [`OpSpec`](super::spec::OpSpec) format string.

use crate::lexer::tokens::IrTokenKind;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Elem {
    /// `$name`
    Var(String),
    /// `type($name)`
    Type(String),
    /// `attr-dict`
    AttrDict,
    /// `:` `,` `->` ...
    Punct(IrTokenKind, &'static str),
    /// A word: `to`, `into`, ...
    Keyword(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub elem: Elem,
    /// Written after whitespace (so printed after one).
    pub space_before: bool,
}

const PUNCT: &[(&str, IrTokenKind)] = &[
    ("->", IrTokenKind::Arrow),
    (",", IrTokenKind::Comma),
    (":", IrTokenKind::Colon),
    ("(", IrTokenKind::LParen),
    (")", IrTokenKind::RParen),
    ("[", IrTokenKind::LBracket),
    ("]", IrTokenKind::RBracket),
    ("<", IrTokenKind::LAngle),
    (">", IrTokenKind::RAngle),
    ("=", IrTokenKind::Eq),
];

/// Splits and classifies a format string. Panics on a malformed one: formats are static data,
/// checked by the spec tests.
pub fn compile(format: &str) -> Vec<Item> {
    let mut out = Vec::new();
    let b = format.as_bytes();
    let mut i = 0;
    let mut space = true;
    while i < b.len() {
        if b[i] == b' ' {
            space = true;
            i += 1;
            continue;
        }
        let rest = &format[i..];

        // punctuation
        if let Some((text, kind)) = PUNCT.iter().find(|(t, _)| rest.starts_with(t)) {
            out.push(Item {
                elem: Elem::Punct(*kind, text),
                space_before: space,
            });
            i += text.len();
            space = false;
            continue;
        }

        // `$name`, `type($name)`, `attr-dict`, a keyword
        let end = rest
            .find(|c: char| {
                c == ' '
                    || c == ','
                    || c == ':'
                    || c == '['
                    || c == ']'
                    || c == '<'
                    || c == '>'
                    || c == '='
            })
            .map_or(rest.len(), |n| n.max(1));
        let (word, consumed) = if let Some(args) = rest.strip_prefix("type(") {
            let close = args.find(')').expect("`type(` without `)` in a format");
            (&rest[..5 + close + 1], 5 + close + 1)
        } else {
            // a `(` or `)` ends a word too
            let stop = rest[..end]
                .find(|c: char| c == '(' || c == ')')
                .unwrap_or(end)
                .max(1);
            (&rest[..stop], stop)
        };
        let elem = if let Some(name) = word.strip_prefix('$') {
            Elem::Var(name.to_owned())
        } else if let Some(inner) = word.strip_prefix("type(").and_then(|s| s.strip_suffix(')')) {
            Elem::Type(inner.trim_start_matches('$').to_owned())
        } else if word == "attr-dict" {
            Elem::AttrDict
        } else {
            Elem::Keyword(word.to_owned())
        };
        out.push(Item {
            elem,
            space_before: space,
        });
        i += consumed;
        space = false;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn elems(f: &str) -> Vec<Elem> {
        compile(f).into_iter().map(|i| i.elem).collect()
    }

    #[test]
    fn words_and_punctuation() {
        assert_eq!(
            elems("$lhs, $rhs attr-dict : type($lhs)"),
            vec![
                Elem::Var("lhs".into()),
                Elem::Punct(IrTokenKind::Comma, ","),
                Elem::Var("rhs".into()),
                Elem::AttrDict,
                Elem::Punct(IrTokenKind::Colon, ":"),
                Elem::Type("lhs".into()),
            ]
        );
    }

    #[test]
    fn keywords_and_glue() {
        let items = compile("$v into $t[$i] : type($t)");
        assert_eq!(items[1].elem, Elem::Keyword("into".into()));
        // `[` is glued to `$t`, `$i` to `[`
        let t = items
            .iter()
            .position(|i| i.elem == Elem::Var("t".into()))
            .unwrap();
        assert!(!items[t + 1].space_before);
        assert!(!items[t + 2].space_before);
        assert!(items[0].space_before);
    }

    #[test]
    fn types_with_arrow() {
        assert_eq!(
            elems("$f ( $args ) : type($f) -> type($r)"),
            vec![
                Elem::Var("f".into()),
                Elem::Punct(IrTokenKind::LParen, "("),
                Elem::Var("args".into()),
                Elem::Punct(IrTokenKind::RParen, ")"),
                Elem::Punct(IrTokenKind::Colon, ":"),
                Elem::Type("f".into()),
                Elem::Punct(IrTokenKind::Arrow, "->"),
                Elem::Type("r".into()),
            ]
        );
    }
}
