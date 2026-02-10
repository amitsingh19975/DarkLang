use std::collections::HashSet;

use super::{
    character_set::{line_charset, ruler_charset},
    point::Point,
    style::Style,
    terminal::{Terminal, layer},
    text_render::TextStyle,
};
use crate::{
    annotated_string::AnnotatedString,
    basic::{Confidence, Diagnostic, Edit, Fix, Label, Level},
    location::{Location, Token, TokenKind},
    renderer::bbox::BBox,
    span::Span,
};
use dark_lang_adt::immutable_str::ImmutableStr;
use smallvec::{SmallVec, smallvec};

type Cursor = Point;

fn render_header(
    term: &mut Terminal,
    d: &Diagnostic,
    label: &Label,
    cursor: &mut Cursor,
) -> std::io::Result<()> {
    let style = Style::new()
        .with_fg(Some(label.level.color()))
        .with_bold(true);
    cursor.set_x(term.put_str(
        cursor.x(),
        cursor.y(),
        label.level.as_str(),
        layer::HEADER,
        style.clone(),
    ));

    if let Some(code) = &d.code {
        if !code.is_empty() {
            term.put(cursor.x(), cursor.y(), '[', layer::HEADER, style.clone());
            *cursor = cursor.right(1);
            for (t, s) in code {
                let s = s.as_ref().unwrap_or(&style).clone();
                cursor.set_x(term.put_str(cursor.x(), cursor.y(), t, layer::HEADER, s));
            }
            term.put(cursor.x(), cursor.y(), ']', layer::HEADER, style.clone());
            *cursor = cursor.right(1);
        }
    }

    term.put(cursor.x(), cursor.y(), ':', layer::HEADER, style);
    *cursor = cursor.right(2);

    let bbox = term.render_text(
        label.message.clone(),
        BBox::new(*cursor, Point::new(term.cols(), Point::MAX)),
        TextStyle::default()
            .with_trim_prefix(true)
            .with_max_line(2)
            .with_overflow(super::text_render::Overflow::End),
        layer::HEADER,
    );
    cursor.set_y(bbox.max.y());

    Ok(())
}

fn render_filename(
    term: &mut Terminal,
    mut bbox: BBox,
    filename: &str,
    line_number: u32,
    col_number: u32,
) -> std::io::Result<BBox> {
    let x = bbox.width();
    let x = term.put_str(
        x,
        bbox.max.y(),
        &format!(
            "{}{}",
            line_charset::TOP_LEFT_CORNER,
            ruler_charset::LEFT_BRACKET,
        ),
        layer::HEADER,
        Style::new()
            .with_fg(Some(super::style::Color::Magenta))
            .with_bold(true),
    );

    let x = term.put_str(
        x,
        bbox.max.y(),
        &format!("{}:{}:{}", filename, line_number, col_number),
        layer::HEADER,
        Style::new().with_bold(true),
    );

    term.put_str(
        x,
        bbox.max.y(),
        &format!("{}", ruler_charset::RIGHT_BRACKET,),
        layer::HEADER,
        Style::new()
            .with_fg(Some(super::style::Color::Magenta))
            .with_bold(true),
    );

    let x = bbox.width();
    term.put_str(
        x,
        bbox.max.y() + 1,
        &format!("{}", ruler_charset::VERTICAL,),
        layer::HEADER,
        Style::new()
            .with_fg(Some(super::style::Color::Magenta))
            .with_bold(true),
    );
    bbox.expand_down(3);
    Ok(bbox)
}

const EXTRA_PADDING: usize = 2;

fn render_ruler(
    term: &mut Terminal,
    line_number: Option<u32>,
    mut ruler_bbox: BBox,
    dotted: bool,
) -> std::io::Result<BBox> {
    let padding = ruler_bbox.width() - 1;
    if let Some(num) = line_number {
        term.put_str(
            ruler_bbox.bottom_left().x(),
            ruler_bbox.bottom_left().y(),
            &format!(
                "{:>width$} {}",
                num,
                ruler_charset::ASCII_VERTICAL,
                width = padding
            ),
            layer::GUTTER,
            Style::new().with_fg(Some(super::style::Color::Magenta)),
        );
    } else {
        term.put_str(
            ruler_bbox.width(),
            ruler_bbox.bottom_left().y(),
            &format!(
                "{}",
                if dotted {
                    ruler_charset::DOTTED_VERTICAL
                } else {
                    ruler_charset::VERTICAL
                },
            ),
            layer::GUTTER,
            Style::new().with_fg(Some(super::style::Color::Magenta)),
        );
    }
    ruler_bbox.expand_down(1);

    Ok(ruler_bbox)
}

pub(crate) fn render_diagnostic(term: &mut Terminal, mut d: Diagnostic) -> std::io::Result<()> {
    let primary = match d.labels.first() {
        Some(l) => l,
        None => return Ok(()),
    };

    assert_eq!(primary.is_primary, true);

    let mut cursor = Cursor::new(0, 0);

    render_header(term, &d, primary, &mut cursor)?;
    // Take the ownership of the vector so we can consume it.
    let tmp = std::mem::take(&mut d.lines);
    // Split the lines if newline is present
    let lines = normalize_newlines(tmp);
    // Get the max number of digits so we can pad the ruler with.
    let max_digits =
        count_digits(lines.iter().fold(0u32, |acc, l| acc.max(l.line)) as usize) + EXTRA_PADDING;

    let labels: SmallVec<_> = std::mem::take(&mut d.labels);
    let fixit: Vec<_> = std::mem::take(&mut d.fixit);
    let (lines, strings) = compute_markers(lines, labels, fixit);
    if lines.is_empty() {
        return Ok(());
    }

    let mut ruler_bbox = BBox::new(
        Point::new(0, cursor.y()),
        Point::new(max_digits, cursor.y()),
    );

    ruler_bbox = render_filename(
        term,
        ruler_bbox,
        lines[0].filename.as_str(),
        lines[0].line,
        lines[0].col(),
    )?;

    let mut content_bbox = BBox::new(
        Point::new(ruler_bbox.width() + EXTRA_PADDING, ruler_bbox.max.y()),
        Point::new(term.cols(), u16::MAX as usize),
    );

    // ruler_bbox = render_ruler(term, None, ruler_bbox, true)?;
    Ok(())
}

fn count_digits(mut num: usize) -> usize {
    let mut d = 0usize;

    while num > 0 {
        d += 1;
        num /= 10;
    }

    return d;
}

fn normalize_newlines(lines: SmallVec<[Location; 1]>) -> SmallVec<[Location; 1]> {
    let mut res: SmallVec<[Location; 1]> = smallvec![];

    for line in lines {
        let filename = line.filename;
        let mut tokens: SmallVec<[Token; 1]> = smallvec![];
        let mut line_number = line.line;

        let start_index = res.len();
        for t in line.tokens {
            // insert tokens until we don't find newline
            let Some(index) = t.text.find("\n") else {
                tokens.push(t);
                continue;
            };
            // [lower]\n[upper]
            let lower: &str = &t.text.as_str()[..index];
            let upper: &str = &t.text.as_str()[index + 1..];
            // insert lower part of text as token
            tokens.push(Token {
                text: lower.into(),
                caret: t.caret,
                kind: t.kind,
            });

            // replace tokens with new token array and get all the tokens before the newline
            let tmp = std::mem::replace(
                &mut tokens,
                smallvec![Token {
                    text: upper.into(),
                    caret: t.caret + index as u32 + 1,
                    kind: t.kind,
                }],
            );

            // insert line before newline
            res.push(Location {
                filename: ImmutableStr::default(),
                line: line_number,
                tokens: tmp,
            });

            // increament newline
            line_number += 1;
        }

        if !tokens.is_empty() {
            res.push(Location {
                filename: ImmutableStr::default(),
                line: line_number,
                tokens,
            });
        }
        res[start_index].filename = filename;
    }

    return res;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Marker {
    Primary {
        message_idx: Option<usize>,
        level: Level,
        uid: u16,
    },
    Secondary {
        message_idx: Option<usize>,
        level: Level,
        uid: u16,
    },
    Insert {
        message_idx: Option<usize>,
        confidence: Confidence,
        uid: u16,
    },
    Delete {
        message_idx: Option<usize>,
        confidence: Confidence,
        uid: u16,
    },
}

impl Marker {
    fn message_idx(&self) -> Option<usize> {
        match self {
            Marker::Primary { message_idx, .. } => *message_idx,
            Marker::Secondary { message_idx, .. } => *message_idx,
            Marker::Insert { message_idx, .. } => *message_idx,
            Marker::Delete { message_idx, .. } => *message_idx,
        }
    }

    fn set_message_idx(&mut self, idx: Option<usize>) {
        match self {
            Marker::Primary { message_idx, .. } => *message_idx = idx,
            Marker::Secondary { message_idx, .. } => *message_idx = idx,
            Marker::Insert { message_idx, .. } => *message_idx = idx,
            Marker::Delete { message_idx, .. } => *message_idx = idx,
        }
    }

    fn uid(&self) -> u16 {
        match self {
            Marker::Primary { uid, .. } => *uid,
            Marker::Secondary { uid, .. } => *uid,
            Marker::Insert { uid, .. } => *uid,
            Marker::Delete { uid, .. } => *uid,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
struct ComputedToken {
    text: ImmutableStr,
    caret: u32,
    kind: TokenKind,
    markers: SmallVec<[Marker; 1]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ComputedLocation {
    filename: ImmutableStr,
    line: u32,
    tokens: SmallVec<[ComputedToken; 1]>,
}

impl From<Location> for ComputedLocation {
    fn from(value: Location) -> Self {
        Self {
            filename: value.filename,
            line: value.line,
            tokens: value.tokens.into_iter().map(|t| t.into()).collect(),
        }
    }
}

impl From<Token> for ComputedToken {
    fn from(value: Token) -> Self {
        Self {
            text: value.text,
            caret: value.caret,
            kind: value.kind,
            markers: smallvec![],
        }
    }
}

impl ComputedLocation {
    pub(super) fn span(&self) -> Span {
        if self.tokens.is_empty() {
            return Span::from_size(self.line as usize, 0);
        } else if self.tokens.len() == 1 {
            return self.tokens[0].span();
        } else {
            return Span::new(
                self.tokens[0].caret as usize,
                self.tokens.last().unwrap().span().end(),
            );
        }
    }

    pub(super) fn col(&self) -> u32 {
        self.line - self.span().start() as u32 + 1
    }
}

impl ComputedToken {
    pub(super) fn col(&self, line: u32) -> u32 {
        self.caret - line
    }

    pub(super) fn span(&self) -> Span {
        Span::from_size(self.caret as usize, self.text.len())
    }
}

fn compute_markers(
    lines: SmallVec<[Location; 1]>,
    labels: SmallVec<[Label; 2]>,
    mut fixit: Vec<Fix>,
) -> (
    SmallVec<[ComputedLocation; 1]>,
    SmallVec<[AnnotatedString; 1]>,
) {
    let mut res = smallvec![];
    let mut strings: SmallVec<[AnnotatedString; 1]> = smallvec![];
    let mut insert_message = |m: &AnnotatedString| {
        if m.is_empty() {
            return None;
        }
        for (idx, s) in strings.iter().enumerate() {
            if s == m {
                return Some(idx);
            }
        }
        let idx = strings.len();
        strings.push(m.clone());
        return Some(idx);
    };

    for line in lines {
        let line_span = line.span();
        // Get the primary marker so we use
        let primary_marker = labels
            .iter()
            .filter(|l| l.is_primary)
            .filter_map(|l| {
                if let Some(span) = l.span {
                    if line_span.contains(&span) {
                        Some(span)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .next()
            .unwrap_or(Span::default());

        let mut fixits = Vec::<(Edit, Option<usize>, Confidence, u16)>::new();
        let mut uid: u16 = 0;

        // Get all the fixit markers in the give locations
        for f in fixit.iter_mut() {
            let idx = fixits.len();
            for e in f.edits.iter_mut() {
                if line_span.contains(&e.span()) {
                    fixits.push((std::mem::take(e), None, f.confidence, uid));
                    uid += 1;
                }
            }

            let id = if let Some(d) = &f.description {
                insert_message(d)
            } else {
                None
            };

            // patch the description id
            for i in idx..fixits.len() {
                fixits[i].1 = id;
            }
        }

        // Get all the markers in the give location
        let spans = labels
            .iter()
            .filter(|l| line_span.contains(&l.span.unwrap_or(primary_marker)))
            .map(|l| {
                let idx = insert_message(&l.message);
                let id = uid;
                uid += 1;
                return (l, idx, id);
            });

        // Two passes:
        //  1. Split or merge tokens based on marker
        //  2. Split or merge tokens based on fixits

        let line = split_marker_pass(line.into(), spans, primary_marker);
        let line = split_fixit_pass(line, fixits);
        let line = fix_computed_lines(line);

        res.push(line);
    }

    return (res, strings);
}

fn split_marker_pass<'a>(
    mut line: ComputedLocation,
    markers: impl Iterator<Item = (&'a Label, Option<usize>, u16)>,
    primary_marker: Span,
) -> ComputedLocation {
    let filename = std::mem::take(&mut line.filename);
    let mut new_line = ComputedLocation {
        filename,
        line: line.line,
        tokens: smallvec![],
    };

    let labels: Vec<(&'a Label, Option<usize>, u16)> = markers.collect();
    let mut split_points = vec![];
    // store span in linear form => [s1, e1, s2, e2, ...]
    for (label, _, _) in &labels {
        let span = label.span.unwrap_or(primary_marker);
        split_points.push(span.start());
        split_points.push(span.end());
    }

    // sort the range so we can have strictly increasing ranges
    split_points.sort();
    split_points.dedup();

    // Split every token at the collected split points
    let mut split_tokens: SmallVec<[ComputedToken; 1]> = smallvec![];

    for tok in line.tokens.drain(..) {
        let span = tok.span();

        // Find split points that fall strictly inside this token
        let mut splits: Vec<usize> = split_points
            .iter()
            .filter(|&&p| p > span.start() && p < span.end())
            .copied()
            .collect();

        if splits.is_empty() {
            split_tokens.push(tok);
        } else {
            splits.push(span.end());
            let txt = tok.text.as_str();
            let mut prev = span.start();
            for split in splits {
                let rel_start = prev - span.start();
                let rel_end = split - span.start();

                let text: &str = &txt[rel_start..rel_end];
                if !text.is_empty() {
                    split_tokens.push(ComputedToken {
                        text: text.into(),
                        caret: prev as u32,
                        kind: tok.kind,
                        markers: smallvec![],
                    });
                }

                prev = split;
            }
        }
    }

    for tok in &mut split_tokens {
        let tok_span = tok.span();
        tok.markers = labels
            .iter()
            .filter(|(m, _, _)| m.span.unwrap_or(primary_marker).intersects(&tok_span))
            .map(|(l, idx, uid)| {
                if l.is_primary {
                    Marker::Primary {
                        message_idx: *idx,
                        level: l.level,
                        uid: *uid,
                    }
                } else {
                    Marker::Secondary {
                        message_idx: *idx,
                        level: l.level,
                        uid: *uid,
                    }
                }
            })
            .collect();

        tok.kind = if tok.markers.is_empty() {
            tok.kind
        } else {
            TokenKind::Marker
        };
    }

    new_line.tokens = split_tokens;
    return new_line;
}

fn split_fixit_pass(
    mut line: ComputedLocation,
    mut fixits: Vec<(Edit, Option<usize>, Confidence, u16)>,
) -> ComputedLocation {
    let filename = std::mem::take(&mut line.filename);
    let mut new_line = ComputedLocation {
        filename,
        line: line.line,
        tokens: smallvec![],
    };

    // Collect all split points from every edit
    let mut split_points: Vec<usize> = Vec::new();
    for (edit, _, _, _) in &fixits {
        match edit {
            Edit::Insert { at, .. } => {
                split_points.push(*at as usize);
            }
            Edit::Replace { span, .. } | Edit::Delete { span } => {
                split_points.push(span.start());
                split_points.push(span.end());
            }
        }
    }
    split_points.sort();
    split_points.dedup();

    // Pass 1: split tokens at all boundary points
    let mut split_tokens: SmallVec<[ComputedToken; 4]> = smallvec![];
    for tok in line.tokens.drain(..) {
        let span = tok.span();
        let mut splits: Vec<usize> = split_points
            .iter()
            .filter(|&&p| p > span.start() && p < span.end())
            .copied()
            .collect();

        if splits.is_empty() {
            split_tokens.push(tok);
        } else {
            splits.push(span.end());
            let txt = tok.text.as_str();
            let mut prev = span.start();
            for split in splits {
                let rel_start = prev - span.start();
                let rel_end = split - span.start();
                let text: &str = &txt[rel_start..rel_end];
                if !text.is_empty() {
                    split_tokens.push(ComputedToken {
                        text: text.into(),
                        caret: prev as u32,
                        kind: tok.kind,
                        markers: tok.markers.clone(),
                    });
                }
                prev = split;
            }
        }
    }

    let mut new_tokens: SmallVec<[ComputedToken; 1]> = smallvec![];
    for tok in split_tokens.iter_mut() {
        let tok_span = tok.span();

        // Check if any Insert lands at the start of this token
        for (edit, message_idx, confidence, uid) in &mut fixits {
            if let Edit::Insert { at, text } = edit {
                if *at as usize == tok_span.start() && !text.is_empty() {
                    new_tokens.push(ComputedToken {
                        text: std::mem::take(text),
                        caret: *at,
                        kind: TokenKind::Inserted,
                        markers: smallvec![Marker::Insert {
                            message_idx: *message_idx,
                            confidence: *confidence,
                            uid: *uid
                        }],
                    });
                }
            }
        }

        // Check if this token is fully covered by a Replace or Delete
        let mut consumed = false;
        for (edit, message_idx, confidence, uid) in &mut fixits {
            match edit {
                Edit::Replace { span, text } if span.contains(&tok_span) => {
                    tok.markers.push(Marker::Delete {
                        message_idx: *message_idx,
                        confidence: *confidence,
                        uid: *uid,
                    });
                    new_tokens.push(ComputedToken {
                        text: std::mem::take(&mut tok.text),
                        caret: tok.caret,
                        kind: TokenKind::Marker,
                        markers: std::mem::take(&mut tok.markers),
                    });
                    consumed = true;

                    // Emit the replacement text once, at the start of the replaced span
                    if tok_span.end() == span.end() {
                        new_tokens.push(ComputedToken {
                            text: std::mem::take(text),
                            caret: span.end() as u32,
                            kind: TokenKind::Inserted,
                            markers: smallvec![Marker::Insert {
                                message_idx: *message_idx,
                                confidence: *confidence,
                                uid: *uid,
                            }],
                        });
                    }
                    break;
                }
                Edit::Delete { span } if span.contains(&tok_span) => {
                    tok.markers.push(Marker::Delete {
                        message_idx: *message_idx,
                        confidence: *confidence,
                        uid: *uid,
                    });
                    new_tokens.push(ComputedToken {
                        text: std::mem::take(&mut tok.text),
                        caret: tok.caret,
                        kind: TokenKind::Marker,
                        markers: std::mem::take(&mut tok.markers),
                    });
                    consumed = true;
                    break;
                }
                _ => {}
            }
        }

        if !consumed {
            new_tokens.push(std::mem::take(tok));
        }
    }

    let end = new_tokens.last().map(|t| t.span().end()).unwrap_or(0);
    for (edit, message_idx, confidence, uid) in &mut fixits {
        if let Edit::Insert { at, text } = edit {
            if *at as usize >= end && !text.is_empty() {
                new_tokens.push(ComputedToken {
                    text: std::mem::take(text),
                    caret: *at,
                    kind: TokenKind::Inserted,
                    markers: smallvec![Marker::Insert {
                        message_idx: *message_idx,
                        confidence: *confidence,
                        uid: *uid
                    }],
                });
            }
        }
    }

    new_line.tokens = new_tokens;
    return new_line;
}

fn fix_computed_lines(mut line: ComputedLocation) -> ComputedLocation {
    // 1. Merge Tokens:
    //      tok1.span() == tok2.span() && tok1.kind == tok2.kind -> merge
    // 2. remove message id from the consecutive markers with same id and kind is marker
    let mut new_tokens: SmallVec<[ComputedToken; 1]> = smallvec![];

    for tok in line.tokens.drain(..) {
        match new_tokens.last_mut() {
            Some(prev) if prev.span() == tok.span() && prev.kind == tok.kind => {
                // Merge markers, deduplicating
                for m in tok.markers {
                    if !prev.markers.contains(&m) {
                        prev.markers.push(m);
                    }
                }
            }
            _ => {
                new_tokens.push(tok);
            }
        }
    }

    let mut last_marker_ids = HashSet::new();
    for tok in &mut new_tokens {
        if tok.kind != TokenKind::Marker {
            continue;
        }
        tok.markers.iter_mut().for_each(|m| {
            if last_marker_ids.contains(&m.uid()) {
                m.set_message_idx(None);
            }
            last_marker_ids.insert(m.uid());
        });
    }

    line.tokens = new_tokens;
    line
}
