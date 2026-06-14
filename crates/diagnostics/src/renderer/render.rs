use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashMap, HashSet},
    ops::{Range, RangeBounds},
};

use super::{
    character_set::{arrow_charset, box_charset, line_charset, list_charset, ruler_charset},
    padding::PaddingValue,
    point::Point,
    style::{Color, Style},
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

const MAX_MESSAGE_BOX_WIDTH: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CursorState {
    x: usize,
    y: usize,
    ruler_start: u16,
    ruler_end: u16,
    content_start: u16,
    content_end: u16,
    number_width: u16,
}

impl CursorState {
    fn move_to_ruler_start(&mut self) {
        self.x = self.ruler_start as usize;
    }

    fn move_to_ruler_end(&mut self) {
        self.x = self.ruler_end as usize;
    }

    fn move_to_content_start(&mut self) {
        self.x = self.content_start as usize;
    }
}

fn render_header(
    term: &mut Terminal,
    d: &Diagnostic,
    label: &Label,
    cursor: &mut CursorState,
) -> std::io::Result<()> {
    let style = Style::new()
        .with_fg(Some(label.level.color()))
        .with_bold(true);
    cursor.x = term.put_str(
        cursor.x,
        cursor.y,
        label.level.as_str(),
        layer::HEADER,
        style.clone(),
    );

    if let Some(code) = &d.code {
        if !code.is_empty() {
            term.put(cursor.x, cursor.y, '[', layer::HEADER, style.clone());
            cursor.x += 1;
            for (t, s) in code {
                let s = s.as_ref().unwrap_or(&style).clone();
                cursor.x = term.put_str(cursor.x, cursor.y, t, layer::HEADER, s);
            }
            term.put(cursor.x, cursor.y, ']', layer::HEADER, style.clone());
            cursor.x += 1;
        }
    }

    term.put(cursor.x, cursor.y, ':', layer::HEADER, style);
    cursor.x += 2;

    let bbox = term.render_text(
        &label.message,
        BBox::new(
            Point::new(cursor.x, cursor.y),
            Point::new(term.cols(), Point::MAX),
        ),
        TextStyle::default()
            .with_trim_prefix(true)
            .with_max_line(2)
            .with_overflow(super::text_render::Overflow::End),
        layer::HEADER,
        Style::default(),
    );
    cursor.y = bbox.max.y() + 1;

    Ok(())
}

fn render_filename(
    term: &mut Terminal,
    cursor: &mut CursorState,
    filename: &str,
    line_number: u32,
    col_number: u32,
) -> std::io::Result<()> {
    if filename.trim().is_empty() {
        return Ok(());
    }

    cursor.move_to_ruler_end();
    let line_info = match (filename, line_number, col_number) {
        (f, 0, 0) => format!("{f}"),
        (f, l, 0) => format!("{f}:{l}"),
        (f, l, c) => format!("{f}:{l}:{c}"),
    };

    cursor.x = term.put_str(
        cursor.x,
        cursor.y,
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

    if !line_info.trim().is_empty() {
        cursor.x = term.put_str(
            cursor.x,
            cursor.y,
            &line_info,
            layer::HEADER,
            Style::new().with_bold(true),
        );
    }

    term.put_str(
        cursor.x,
        cursor.y,
        &format!("{}", ruler_charset::RIGHT_BRACKET,),
        layer::HEADER,
        Style::new()
            .with_fg(Some(super::style::Color::Magenta))
            .with_bold(true),
    );

    cursor.move_to_ruler_end();
    term.put_str(
        cursor.x,
        cursor.y + 1,
        &format!("{}", ruler_charset::VERTICAL),
        layer::HEADER,
        Style::new()
            .with_fg(Some(super::style::Color::Magenta))
            .with_bold(true),
    );
    cursor.y += 2;
    Ok(())
}

const EXTRA_PADDING: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum RulerKind {
    VerticalConnector,
    Dotted,
    RightConnector,
    ClosedRightConnector,
}

impl From<RulerKind> for char {
    fn from(value: RulerKind) -> Self {
        match value {
            RulerKind::VerticalConnector => ruler_charset::VERTICAL,
            RulerKind::Dotted => ruler_charset::DOTTED_VERTICAL,
            RulerKind::RightConnector => box_charset::RIGHT_CONNECTOR,
            RulerKind::ClosedRightConnector => box_charset::BOTTOM_LEFT_CORNER,
        }
    }
}

fn render_ruler(
    term: &mut Terminal,
    line_number: Option<u32>,
    color: Option<Color>,
    cursor: &mut CursorState,
    fallback: RulerKind,
) -> std::io::Result<()> {
    cursor.move_to_ruler_start();
    if let Some(num) = line_number {
        term.put_str(
            cursor.x,
            cursor.y,
            &format!(
                "{:>width$} {}",
                num,
                ruler_charset::ASCII_VERTICAL,
                width = cursor.number_width as usize
            ),
            layer::GUTTER,
            Style::new().with_fg(Some(color.unwrap_or(Color::Magenta))),
        );
    } else {
        cursor.move_to_ruler_end();
        term.put_str(
            cursor.x,
            cursor.y,
            &format!("{}", char::from(fallback)),
            layer::GUTTER,
            Style::new().with_fg(Some(color.unwrap_or(Color::Magenta))),
        );
    }
    cursor.y += 1;

    Ok(())
}

fn render_ruler_range(
    term: &mut Terminal,
    line_number: Option<u32>,
    color: Option<Color>,
    cursor: &mut CursorState,
    range_y: Range<usize>,
    fallback: RulerKind,
) -> std::io::Result<()> {
    let old_cursor = *cursor;
    let std::ops::Bound::Included(&start) = range_y.start_bound() else {
        return Ok(());
    };

    cursor.y = start;
    for _ in range_y {
        render_ruler(term, line_number, color, cursor, fallback)?;
    }

    *cursor = old_cursor;
    Ok(())
}

pub(crate) fn render_diagnostic(term: &mut Terminal, mut d: Diagnostic) -> std::io::Result<()> {
    let primary = match d.labels.first() {
        Some(l) => l,
        None => return Ok(()),
    };

    assert_eq!(primary.is_primary, true);

    // Byte offset of the primary label, used to render its line first.
    let primary_start = primary.span.map(|s| s.start());

    // Take the ownership of the vector so we can consume it.
    let mut tmp = std::mem::take(&mut d.lines);
    tmp.sort_by_key(|l| l.line_caret);

    // Always render the primary (error) line first, then the remaining lines in
    // source order. Without this, an earlier-line secondary (e.g. a "first
    // defined here" note) would print above the error itself.
    let primary_line = primary_start.and_then(|ps| {
        tmp.iter()
            .rev()
            .find(|l| (l.line_caret as usize) <= ps)
            .map(|l| l.line)
    });
    if let Some(pl) = primary_line {
        tmp.sort_by_key(|l| (l.line != pl, l.line_caret));
    }
    // Split the lines if newline is present
    let lines = normalize_newlines(tmp);
    // Get the max number of digits so we can pad the ruler with.
    let max_digits = count_digits(lines.iter().fold(0u32, |acc, l| acc.max(l.line)) as usize);

    let mut cursor = CursorState {
        x: 0,
        y: 0,
        ruler_start: 1,
        ruler_end: (max_digits + EXTRA_PADDING) as u16,
        content_start: (max_digits + EXTRA_PADDING * 2) as u16,
        content_end: term.cols() as u16,
        number_width: max_digits as u16,
    };

    render_header(term, &d, primary, &mut cursor)?;

    let labels: SmallVec<_> = std::mem::take(&mut d.labels);
    let fixit: Vec<_> = std::mem::take(&mut d.fixit);
    let (lines, strings) = compute_markers(lines, labels, fixit);
    if lines.is_empty() {
        return Ok(());
    }

    let mut line_number = lines[0].line;
    let mut col_number = lines[0].col();

    'outer: for line in lines.iter() {
        for t in &line.tokens {
            for m in &t.markers {
                match m {
                    Marker::Primary { .. } => {
                        line_number = line.line;
                        col_number = t.caret.saturating_sub(line.line_caret) + 1;
                        break 'outer;
                    }
                    _ => {}
                }
            }
        }
    }

    render_filename(
        term,
        &mut cursor,
        lines[0].filename.as_str(),
        line_number,
        col_number,
    )?;

    render_content(term, lines, strings, &mut cursor)?;

    render_orphan_content(
        term,
        std::mem::take(&mut d.notes),
        std::mem::take(&mut d.help),
        &mut cursor,
    )
}

fn render_content(
    term: &mut Terminal,
    lines: SmallVec<[ComputedLocation; 1]>,
    strings: SmallVec<[AnnotatedString; 1]>,
    cursor: &mut CursorState,
) -> std::io::Result<()> {
    if lines.is_empty() {
        return Ok(());
    }

    let mut last_line_number = lines[0].line;
    let mut positions: HashMap<Marker, Vec<(Point, usize)>> = HashMap::new();

    const MIN_GAP_FOR_ELLIPSIS: u32 = 3;

    for mut line in lines.into_iter() {
        let current_line_number = line.line;
        // Saturating: lines may be emitted out of source order (the primary line
        // is rendered first), so a later line number can be smaller.
        let gap_size = current_line_number.saturating_sub(last_line_number);
        let has_markers = line.tokens.iter().any(|t| !t.markers.is_empty());
        if gap_size > MIN_GAP_FOR_ELLIPSIS && !has_markers {
            render_ruler(term, None, None, cursor, RulerKind::Dotted)?;
            cursor.move_to_content_start();
            term.put_str(
                cursor.x + 4,
                cursor.y - 1,
                &format!("... skipped {} lines ...", gap_size), // Uses line number gap
                layer::MESSAGE,
                Style::default()
                    .with_fg(Some(Color::Magenta))
                    .with_italic(true)
                    .with_dimmed(true),
            );
            continue;
        }

        last_line_number = current_line_number;

        let tokens = std::mem::take(&mut line.tokens);
        term.render_tokens(&mut positions, line.line, line.line_caret, tokens, cursor)?;
    }

    let mut position_to_markers: HashMap<Point, SmallVec<[(Marker, usize); 1]>> = HashMap::new();
    positions.into_iter().for_each(|(k, vs)| {
        for (p, len) in vs {
            position_to_markers
                .entry(p)
                .or_insert(smallvec![])
                .push((k, len));
        }
    });

    render_marker_message(term, cursor, position_to_markers, strings)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MessageType {
    /// Informational note (e.g., "note: candidate function defined here")
    Note = 1,
    /// Helpful suggestion for improvement
    Help = 1 << 1,
    /// Warning that doesn't prevent compilation
    Warning = 1 << 2,
    /// Inserted token
    Insert = 1 << 3,
    /// Error that prevents successful compilation
    Error = 1 << 4,
    /// Deleted token
    Delete = 1 << 5,
    /// Deleted token
    Replaced = 1 << 6,
    /// Fatal error that stops compilation immediately
    Fatal = 1 << 7,
}

impl MessageType {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Note => "Note",
            Self::Help => "Help",
            Self::Warning => "Warning",
            Self::Error => "Error",
            Self::Fatal => "Fatal Error",
            Self::Insert => "Insert",
            Self::Delete => "Delete",
            Self::Replaced => "Replaced",
        }
    }

    fn style(&self) -> Style {
        match self {
            Self::Note => Style::default().with_fg(Some(Color::Cyan)),
            Self::Help => Style::default().with_fg(Some(Color::Green)),
            Self::Warning => Style::default().with_fg(Some(Color::Yellow)),
            Self::Error => Style::default().with_fg(Some(Color::Red)),
            Self::Fatal => Style::default().with_fg(Some(Color::Magenta)),
            Self::Insert => Style::default().with_fg(Some(Color::Green)),
            Self::Delete => Style::default().with_fg(Some(Color::Red)),
            Self::Replaced => Style::default().with_fg(Some(Color::Blue)),
        }
    }

    fn z_offset(&self) -> u8 {
        match self {
            MessageType::Note => 0,
            MessageType::Help => 1,
            MessageType::Warning => 2,
            MessageType::Insert => 3,
            MessageType::Error => 4,
            MessageType::Delete => 5,
            MessageType::Replaced => 6,
            MessageType::Fatal => 7,
        }
    }
}

impl From<usize> for MessageType {
    fn from(value: usize) -> Self {
        match value {
            1 => Self::Note,
            2 => Self::Help,
            4 => Self::Warning,
            8 => Self::Insert,
            16 => Self::Error,
            32 => Self::Delete,
            64 => Self::Replaced,
            128 => Self::Fatal,
            _ => Self::Fatal,
        }
    }
}

impl MessageType {
    const ALL: &'static [MessageType] = &[
        Self::Note,
        Self::Help,
        Self::Warning,
        Self::Insert,
        Self::Error,
        Self::Delete,
        Self::Replaced,
        Self::Fatal,
    ];

    fn iter_from_bitmask(bitmask: usize) -> impl Iterator<Item = MessageType> {
        Self::ALL
            .iter()
            .copied()
            .filter(move |l| bitmask & (*l as usize) != 0)
    }
}

impl From<Level> for MessageType {
    fn from(value: Level) -> Self {
        match value {
            Level::Note => Self::Note,
            Level::Help => Self::Help,
            Level::Warning => Self::Warning,
            Level::Error => Self::Error,
            Level::Fatal => Self::Fatal,
        }
    }
}

fn render_marker_message(
    term: &mut Terminal,
    cursor: &mut CursorState,
    markers: HashMap<Point, SmallVec<[(Marker, usize); 1]>>,
    strings: SmallVec<[AnnotatedString; 1]>,
) -> std::io::Result<()> {
    let mut old_marker_bbox: Vec<BBox> = Vec::new();
    let mut markers: Vec<(Point, SmallVec<[(Marker, usize); 1]>)> = markers.into_iter().collect();
    markers.sort_by_key(|(p, _)| p.x());

    let mut marker_message_mapping: Vec<(
        BBox,  /*message box*/
        Point, /*marker*/
        Style,
        u8, /*z_offset*/
    )> = Vec::new();

    let mut already_rendered_message_list = HashMap::new();

    let old_y = cursor.y;
    let mut min_y = Point::MAX;
    for (p, ms) in markers.into_iter().rev() {
        let mut items: Vec<_> = ms
            .into_iter()
            .map(|(m, len)| match m {
                Marker::Primary { level, .. } => (MessageType::from(level), None, None, 0, len),
                Marker::Secondary {
                    message_idx, level, ..
                } => (MessageType::from(level), message_idx.clone(), None, 1, len),
                Marker::Insert {
                    message_idx,
                    confidence,
                    ..
                } => (MessageType::Insert, message_idx, Some(confidence), 2, len),
                Marker::Delete {
                    message_idx,
                    confidence,
                    is_replace,
                    ..
                } => (
                    if is_replace {
                        MessageType::Replaced
                    } else {
                        MessageType::Delete
                    },
                    message_idx,
                    Some(confidence),
                    2,
                    len,
                ),
            })
            .collect();
        items.sort_by_key(|(_, _, _, z, _)| *z);
        let max_len = items
            .iter()
            .fold(1usize, |acc, (_, _, _, _, len)| acc.max(*len));

        let mut marker_chars = vec!['~'; max_len];
        for (t, _, _, _, len) in &items {
            match t {
                MessageType::Insert => marker_chars[..*len].fill('+'),
                MessageType::Delete => marker_chars[..*len].fill('x'),
                _ => {}
            }
        }

        let marker_position = p.down(1);
        for (i, c) in marker_chars.into_iter().enumerate() {
            term.put(
                marker_position.x() + i,
                marker_position.y(),
                c,
                layer::MARKER,
                items.last().unwrap().0.style(),
            )
        }

        let items: Vec<_> = items
            .into_iter()
            .filter(|(_, id, _, _, _)| id.is_some())
            .map(|(m, id, c, _, _)| (m, id.unwrap(), c))
            .collect();

        if items.is_empty() {
            continue;
        }

        let Some((bbox, style, z_offset)) = term.render_list(
            items,
            strings.as_slice(),
            cursor,
            marker_position.x() + 1,
            old_y,
            &mut old_marker_bbox,
            &mut already_rendered_message_list,
        )?
        else {
            continue;
        };

        term.put(
            marker_position.x(),
            marker_position.y(),
            arrow_charset::TOP,
            layer::LINE,
            style.clone(),
        );
        min_y = min_y.min(marker_position.y() + 1);
        marker_message_mapping.push((bbox, marker_position, style, z_offset));
    }

    let mut max_y = cursor.y + 1;
    cursor.y = old_y;
    for bbox in old_marker_bbox {
        max_y = max_y.max(bbox.max.y())
    }

    render_ruler_range(
        term,
        None,
        None,
        cursor,
        cursor.y..max_y,
        RulerKind::VerticalConnector,
    )?;
    cursor.y = max_y;

    let container = BBox::new(
        Point::new(cursor.content_start as usize - EXTRA_PADDING + 1, min_y),
        Point::new(cursor.content_end as usize, max_y),
    );

    for (bbox, marker_point, style, z_offset) in marker_message_mapping {
        term.render_path(bbox, marker_point.down(1), style, z_offset, container)?;
    }

    Ok(())
}

fn render_orphan_content(
    term: &mut Terminal,
    notes: Vec<AnnotatedString>,
    help: Vec<AnnotatedString>,
    cursor: &mut CursorState,
) -> std::io::Result<()> {
    render_ruler(term, None, None, cursor, RulerKind::VerticalConnector)?;
    render_ruler(term, None, None, cursor, RulerKind::VerticalConnector)?;
    let mut last_connector: Option<(CursorState, Color)> = None;
    let mut orphans: Vec<_> = notes.into_iter().map(|n| (n, Level::Note)).collect();

    for h in help {
        orphans.push((h, Level::Help));
    }

    let orphans_len = orphans.len();
    for (idx, (orphan, level)) in orphans.into_iter().enumerate() {
        let color = level.color();
        let title = MessageType::from(level).as_str();
        let y = cursor.y;

        last_connector = Some((*cursor, color));
        render_ruler(term, None, Some(color), cursor, RulerKind::RightConnector)?;
        let content = BBox::new(
            Point::new(cursor.content_start as usize, y - 1),
            Point::new(cursor.content_end as usize, Point::MAX),
        );
        for x in cursor.ruler_end as usize + 1..content.min.x() {
            term.put(
                x,
                y,
                box_charset::HORIZONTAL,
                layer::CONNECTOR,
                Style::default().with_fg(Some(color)),
            );
        }
        let content = term.render_text_with_box(
            Some(title.into()),
            &orphan,
            content,
            TextStyle::default(),
            layer::MESSAGE,
            PaddingValue::axes(1, 2),
            Style::default().with_fg(Some(color)).with_bold(true),
            Style::default(),
            Some(Style::default().with_fg(Some(color))),
        );

        if orphans_len > idx + 1 {
            for _ in y..=content.max.y() {
                render_ruler(term, None, None, cursor, RulerKind::VerticalConnector)?;
            }
        }
    }

    if let Some((mut cursor, color)) = last_connector {
        render_ruler(
            term,
            None,
            Some(color),
            &mut cursor,
            RulerKind::ClosedRightConnector,
        )?;
    }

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
        let mut line_number = line.line;
        let mut current_tokens: SmallVec<[Token; 1]> = smallvec![];
        let mut current_line_caret = line.line_caret;
        let mut current_offset_in_line = 0u32;
        let start_index = res.len();

        for token in line.tokens {
            let mut text = token.text.as_str();
            let mut caret_base = token.caret;

            while let Some(index) = text.find('\n') {
                let lower = &text[..index];
                let upper = &text[index + 1..];

                // push lower part
                if !lower.is_empty() {
                    current_tokens.push(Token {
                        text: lower.into(),
                        caret: caret_base,
                        kind: token.kind,
                    });
                    current_offset_in_line += lower.len() as u32;
                }

                // finalize current line
                res.push(Location {
                    filename: ImmutableStr::default(),
                    line: line_number,
                    line_caret: current_line_caret,
                    tokens: std::mem::take(&mut current_tokens),
                });

                // move to next line
                line_number += 1;
                current_line_caret = caret_base + index as u32 + 1;
                current_offset_in_line = 0;

                // continue with upper part
                text = upper;
                caret_base += index as u32 + 1;
            }

            if !text.is_empty() {
                current_tokens.push(Token {
                    text: text.into(),
                    caret: caret_base,
                    kind: token.kind,
                });
                current_offset_in_line += text.len() as u32;
            }
        }

        if !current_tokens.is_empty() {
            res.push(Location {
                filename: ImmutableStr::default(),
                line: line_number,
                line_caret: current_line_caret,
                tokens: current_tokens,
            });
        }

        if start_index < res.len() {
            res[start_index].filename = filename;
        }
    }

    res
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Marker {
    Primary {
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
        padding: (u16 /*left*/, u16 /*right*/),
    },
    Delete {
        message_idx: Option<usize>,
        confidence: Confidence,
        uid: u16,
        is_replace: bool,
    },
}

impl Marker {
    fn message_idx(&self) -> Option<usize> {
        match self {
            Marker::Primary { .. } => None,
            Marker::Secondary { message_idx, .. } => *message_idx,
            Marker::Insert { message_idx, .. } => *message_idx,
            Marker::Delete { message_idx, .. } => *message_idx,
        }
    }

    fn set_message_idx(&mut self, idx: Option<usize>) {
        match self {
            Marker::Primary { .. } => {}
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

    fn weight(&self) -> usize {
        match self {
            Marker::Primary { .. } => 9,
            Marker::Secondary { .. } => 8,
            Marker::Insert { .. } => 10,
            Marker::Delete { .. } => 10,
        }
    }

    fn padding(&self) -> (u16, u16) {
        match self {
            Marker::Insert { padding, .. } => *padding,
            _ => (0, 0),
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

impl ComputedToken {
    fn token_width(&self) -> usize {
        if self.kind == TokenKind::Inserted {
            if let Some(marker) = self.markers.first() {
                let (left_pad, right_pad) = marker.padding();
                self.text.len() + left_pad as usize + right_pad as usize
            } else {
                self.text.len()
            }
        } else {
            self.text.len()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ComputedLocation {
    filename: ImmutableStr,
    line: u32,
    line_caret: u32,
    tokens: SmallVec<[ComputedToken; 1]>,
}

impl From<Location> for ComputedLocation {
    fn from(value: Location) -> Self {
        Self {
            filename: value.filename,
            line: value.line,
            line_caret: value.line_caret,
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
            return Span::from_size(self.line_caret as usize, 0);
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
        (self.span().start() as u32).saturating_sub(self.line_caret) + 1
    }
}

impl ComputedToken {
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

    let mut uids: HashMap<usize, u16> = HashMap::new();
    let mut uid: u16 = 0;

    for label in &labels {
        uids.insert(label as *const Label as usize, uid);
        uid += 1;
    }

    for fixit in &fixit {
        for e in &fixit.edits {
            uids.insert(e as *const Edit as usize, uid);
            uid += 1;
        }
    }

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

        // Get all the fixit markers in the give locations
        for f in fixit.iter_mut() {
            let idx = fixits.len();
            for e in f.edits.iter_mut() {
                if line_span.contains(&e.span()) {
                    let uid = uids
                        .get(&(e as *const Edit as usize))
                        .copied()
                        .expect("must be precomputed");
                    fixits.push((std::mem::take(e), None, f.confidence, uid));
                }
            }

            let id = if let Some(d) = &f.description {
                if d.is_empty() {
                    None
                } else {
                    insert_message(d)
                }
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
            .filter(|l| line_span.intersects(&l.span.unwrap_or(primary_marker)))
            .map(|l| {
                let uid = uids
                    .get(&(l as *const Label as usize))
                    .copied()
                    .expect("must be precomputed");
                let idx = if l.message.is_empty() || l.is_primary {
                    None
                } else {
                    insert_message(&l.message)
                };
                return (l, idx, uid);
            });

        // Two passes:
        //  1. Split or merge tokens based on marker
        //  2. Split or merge tokens based on fixits

        let line = split_marker_pass(line.into(), spans, primary_marker);
        let line = split_fixit_pass(line, fixits, primary_marker);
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
        line_caret: line.line_caret,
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
    primary_marker: Span,
) -> ComputedLocation {
    let filename = std::mem::take(&mut line.filename);
    let mut new_line = ComputedLocation {
        filename,
        line: line.line,
        line_caret: line.line_caret,
        tokens: smallvec![],
    };

    // Collect all split points from every edit
    let mut split_points: Vec<usize> = Vec::new();
    for (edit, _, _, _) in &mut fixits {
        match edit {
            Edit::Insert { at, relative, .. } => {
                let pos = *at as usize + if *relative { primary_marker.start() } else { 0 };
                *at = pos as u32;
                split_points.push(pos);
            }
            Edit::Replace { span, relative, .. } | Edit::Delete { span, relative } => {
                let new_span = if *relative {
                    Span::from_size(span.start() + primary_marker.start(), span.size())
                } else {
                    *span
                };

                *span = new_span;

                split_points.push(new_span.start());
                split_points.push(new_span.end());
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
            if let Edit::Insert {
                at,
                text,
                padding,
                relative,
            } = edit
            {
                if *at as usize == tok_span.start() && !text.is_empty() {
                    new_tokens.push(ComputedToken {
                        text: std::mem::take(text),
                        caret: *at,
                        kind: TokenKind::Inserted,
                        markers: smallvec![Marker::Insert {
                            message_idx: *message_idx,
                            confidence: *confidence,
                            uid: *uid,
                            padding: *padding
                        }],
                    });
                }
            }
        }

        // Check if this token is fully covered by a Replace or Delete
        let mut consumed = false;
        for (edit, message_idx, confidence, uid) in &mut fixits {
            match edit {
                Edit::Replace { span, text, .. } if span.contains(&tok_span) => {
                    tok.markers.push(Marker::Delete {
                        message_idx: *message_idx,
                        confidence: *confidence,
                        uid: *uid,
                        is_replace: true,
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
                                message_idx: None,
                                confidence: *confidence,
                                uid: *uid,
                                padding: (0, 0)
                            }],
                        });
                    }
                    break;
                }
                Edit::Delete { span, .. } if span.contains(&tok_span) => {
                    tok.markers.push(Marker::Delete {
                        message_idx: *message_idx,
                        confidence: *confidence,
                        uid: *uid,
                        is_replace: false,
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
        if let Edit::Insert {
            at, text, padding, ..
        } = edit
        {
            if *at as usize >= end && !text.is_empty() {
                new_tokens.push(ComputedToken {
                    text: std::mem::take(text),
                    caret: *at,
                    kind: TokenKind::Inserted,
                    markers: smallvec![Marker::Insert {
                        message_idx: *message_idx,
                        confidence: *confidence,
                        uid: *uid,
                        padding: *padding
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

const MAX_DISTANCE_FROM_MARKER: isize = 20;
const BOX_MARGIN: usize = 2; // Spacing between boxes to prevent border overlap

fn find_non_overlapping_position(
    old_marker_bboxs: &[BBox],
    marker: Point,
    natural_width: usize,
    natural_height: usize,
    container: BBox,
) -> Point {
    let marker_x = marker.x() as isize;
    let marker_y = marker.y() as isize;

    let create_bbox_with_margin = |x: usize, y: usize| -> BBox {
        BBox::new(
            Point::new(x.saturating_sub(BOX_MARGIN), y.saturating_sub(BOX_MARGIN)),
            Point::new(
                x + natural_width + BOX_MARGIN,
                y + natural_height + BOX_MARGIN,
            ),
        )
    };

    // Try original position first
    let candidate_bbox = create_bbox_with_margin(marker.x(), marker.y());
    if !old_marker_bboxs
        .iter()
        .any(|b| b.intersects(candidate_bbox))
    {
        return marker;
    }

    // Search in expanding rings around the marker
    // Priority: right, down, left, up
    let max_distance = 50isize;

    for distance in 1..=max_distance {
        // Try horizontally first (left and right within MAX_DISTANCE_FROM_MARKER)
        if distance <= MAX_DISTANCE_FROM_MARKER {
            for &dx in &[distance, -distance] {
                let candidate_x = marker_x + dx;

                // Check horizontal bounds
                if candidate_x < container.min.x() as isize + BOX_MARGIN as isize
                    || candidate_x + natural_width as isize + BOX_MARGIN as isize
                        > container.max.x() as isize
                {
                    continue;
                }

                // Try at same y-level first
                let candidate_y = marker_y;
                if candidate_y >= container.min.y() as isize + BOX_MARGIN as isize
                    && candidate_y + natural_height as isize + BOX_MARGIN as isize
                        <= container.max.y() as isize
                {
                    let candidate_bbox =
                        create_bbox_with_margin(candidate_x as usize, candidate_y as usize);

                    if !old_marker_bboxs
                        .iter()
                        .any(|b| b.intersects(candidate_bbox))
                    {
                        return Point::new(candidate_x as usize, candidate_y as usize);
                    }
                }
            }
        }

        // Try vertically (down and up)
        for &dy in &[distance, -distance] {
            let candidate_y = marker_y + dy;

            // Check vertical bounds
            if candidate_y < container.min.y() as isize + BOX_MARGIN as isize
                || candidate_y + natural_height as isize + BOX_MARGIN as isize
                    > container.max.y() as isize
            {
                continue;
            }

            // Try positions within horizontal distance
            for dx in -MAX_DISTANCE_FROM_MARKER..=MAX_DISTANCE_FROM_MARKER {
                let candidate_x = marker_x + dx;

                // Check horizontal bounds
                if candidate_x < container.min.x() as isize + BOX_MARGIN as isize
                    || candidate_x + natural_width as isize + BOX_MARGIN as isize
                        > container.max.x() as isize
                {
                    continue;
                }

                let candidate_bbox =
                    create_bbox_with_margin(candidate_x as usize, candidate_y as usize);

                if !old_marker_bboxs
                    .iter()
                    .any(|b| b.intersects(candidate_bbox))
                {
                    return Point::new(candidate_x as usize, candidate_y as usize);
                }
            }
        }
    }

    // Fallback: clamp to container bounds
    let x = marker_x
        .max(container.min.x() as isize + BOX_MARGIN as isize)
        .min(
            (container.max.x() as isize)
                .saturating_sub(natural_width as isize + BOX_MARGIN as isize),
        ) as usize;
    let y = marker_y
        .max(container.min.y() as isize + BOX_MARGIN as isize)
        .min(
            (container.max.y() as isize)
                .saturating_sub(natural_height as isize + BOX_MARGIN as isize),
        ) as usize;

    Point::new(x, y)
}

impl Terminal {
    fn render_tokens(
        &mut self,
        positions: &mut HashMap<Marker, Vec<(Point, usize)>>,
        line: u32,
        line_caret: u32,
        tokens: SmallVec<[ComputedToken; 1]>,
        cursor: &mut CursorState,
    ) -> std::io::Result<()> {
        render_ruler(self, Some(line), None, cursor, RulerKind::Dotted)?;
        cursor.move_to_content_start();

        if tokens.is_empty() {
            cursor.y += 1;
            return Ok(());
        }

        let content_bbox = BBox::new(
            Point::new(cursor.x, cursor.y),
            Point::new(cursor.content_end as usize, Point::MAX),
        );

        let has_markers = tokens.iter().any(|t| !t.markers.is_empty());
        let mut max_bottom_padding = 0usize;

        // Calculate column positions for each token relative to line start
        let mut insert_offset = 0;
        let token_columns: Vec<usize> = tokens
            .iter()
            .map(|tok| {
                let col = tok.caret.saturating_sub(line_caret) as usize + insert_offset;
                if tok.kind == TokenKind::Inserted {
                    insert_offset += tok.token_width()
                }
                col
            })
            .collect();

        // Find the content span
        let min_col = 0; // Always start from column 0 to preserve indentation

        let max_col = token_columns
            .iter()
            .zip(&tokens)
            .map(|(&col, tok)| col + tok.token_width())
            .max()
            .unwrap_or(0);

        let total_width = max_col - min_col;
        let available_width = content_bbox.width();

        if total_width <= available_width {
            // Case 1: Line fits — render all tokens with proper spacing
            let render_start_x = cursor.x;
            let mut current_col = 0;

            for (i, tok) in tokens.iter().enumerate() {
                let tok_col = token_columns[i];

                // Fill gap with spaces (this includes leading indentation)
                while current_col < tok_col {
                    self.put(
                        render_start_x + current_col,
                        cursor.y - 1,
                        ' ',
                        layer::SYNTAX,
                        Style::default(),
                    );
                    current_col += 1;
                }

                // Render the token
                let x = render_start_x + tok_col;
                let (_, bottom_padding) = self.render_token(tok, x, cursor.y - 1, positions)?;
                max_bottom_padding = max_bottom_padding.max(bottom_padding);

                // Update current column to the end of this token
                current_col = tok_col + tok.token_width();
            }

            let new_y = cursor.y + max_bottom_padding;
            render_ruler_range(self, None, None, cursor, cursor.y..new_y, RulerKind::Dotted)?;
            cursor.y = new_y;
        } else if !has_markers {
            // Case 2: Line overflows but no markers — show from start with ellipsis
            let render_start_x = cursor.x;
            let visible_end = available_width.saturating_sub(3);
            let mut current_col = 0;

            for (i, tok) in tokens.iter().enumerate() {
                let tok_col = token_columns[i];
                let tok_end = tok_col + tok.token_width();

                if tok_end > visible_end {
                    break;
                }

                // Fill gap with spaces
                while current_col < tok_col && current_col < visible_end {
                    self.put(
                        render_start_x + current_col,
                        cursor.y - 1,
                        ' ',
                        layer::SYNTAX,
                        Style::default(),
                    );
                    current_col += 1;
                }

                // Render token
                let x = render_start_x + tok_col;
                let (_, bottom_padding) = self.render_token(tok, x, cursor.y - 1, positions)?;
                max_bottom_padding = max_bottom_padding.max(bottom_padding);
                current_col = tok_end;
            }

            self.put_str(
                render_start_x + visible_end,
                cursor.y - 1,
                "...",
                layer::SYNTAX,
                Style::default().with_dimmed(true),
            );

            let new_y = cursor.y + max_bottom_padding;
            render_ruler_range(self, None, None, cursor, cursor.y..new_y, RulerKind::Dotted)?;
            cursor.y = new_y;
        } else {
            // Case 3: Line overflows WITH markers

            // Find marker column range
            let marker_cols: Vec<usize> = tokens
                .iter()
                .enumerate()
                .filter(|(_, tok)| !tok.markers.is_empty())
                .flat_map(|(i, tok)| {
                    let start = token_columns[i];
                    let end = start + tok.token_width();
                    vec![start, end]
                })
                .collect();

            if marker_cols.is_empty() {
                let new_y = cursor.y + max_bottom_padding;
                render_ruler_range(self, None, None, cursor, cursor.y..new_y, RulerKind::Dotted)?;
                cursor.y = new_y;
                return Ok(());
            }

            let marker_min = *marker_cols.iter().min().unwrap();
            let marker_max = *marker_cols.iter().max().unwrap();

            // Try to show context around markers
            const CONTEXT_COLS: usize = 10;
            let ideal_start = marker_min.saturating_sub(CONTEXT_COLS);
            let ideal_end = (marker_max + CONTEXT_COLS).min(max_col);

            let (visible_start, visible_end, show_left_ellipsis, show_right_ellipsis) =
                if ideal_end - ideal_start <= available_width {
                    (ideal_start, ideal_end, ideal_start > 0, ideal_end < max_col)
                } else {
                    (marker_min, marker_max, marker_min > 0, marker_max < max_col)
                };

            let render_start_x = cursor.x + if show_left_ellipsis { 3 } else { 0 };

            // Render left ellipsis
            if show_left_ellipsis {
                self.put_str(
                    cursor.x,
                    cursor.y - 1,
                    "...",
                    layer::SYNTAX,
                    Style::default().with_dimmed(true),
                );
            }

            let mut current_col = visible_start;

            // Render tokens in visible range
            for (i, tok) in tokens.iter().enumerate() {
                let tok_col = token_columns[i];
                let tok_end = tok_col + tok.token_width();

                // Skip tokens outside visible range
                if tok_end <= visible_start || tok_col >= visible_end {
                    continue;
                }

                // Fill gap with spaces
                let render_col_start = tok_col.max(visible_start);
                while current_col < render_col_start && current_col < visible_end {
                    let x = render_start_x + (current_col - visible_start);
                    self.put(x, cursor.y - 1, ' ', layer::SYNTAX, Style::default());
                    current_col += 1;
                }

                // Calculate render position
                let col_offset = tok_col.saturating_sub(visible_start);
                let x = render_start_x + col_offset;

                if tok_col < visible_start {
                    // Token starts before visible range - clip it
                    let clip_amount = visible_start - tok_col;
                    if clip_amount >= tok.text.len() {
                        continue;
                    }

                    let visible_text = &tok.text.as_str()[clip_amount..];
                    let marker_point = Point::new(x, cursor.y - 1);
                    let style = self.token_style(tok);
                    self.put_str(x, cursor.y - 1, visible_text, layer::SYNTAX, style);

                    for marker in &tok.markers {
                        positions
                            .entry(*marker)
                            .or_insert(vec![])
                            .push((marker_point, visible_text.len()));
                        if marker.message_idx().is_some() {
                            max_bottom_padding = max_bottom_padding.max(2);
                        } else {
                            max_bottom_padding = max_bottom_padding.max(1);
                        }
                    }
                    current_col = visible_start + visible_text.len();
                } else if tok_end > visible_end {
                    // Token extends beyond visible range
                    let visible_len = visible_end.saturating_sub(tok_col).min(tok.text.len());
                    let visible_text = &tok.text.as_str()[..visible_len];
                    let marker_point = Point::new(x, cursor.y - 1);
                    let style = self.token_style(tok);
                    self.put_str(x, cursor.y - 1, visible_text, layer::SYNTAX, style);

                    for marker in &tok.markers {
                        positions
                            .entry(*marker)
                            .or_insert(vec![])
                            .push((marker_point, visible_text.len()));
                        if marker.message_idx().is_some() {
                            max_bottom_padding = max_bottom_padding.max(2);
                        } else {
                            max_bottom_padding = max_bottom_padding.max(1);
                        }
                    }
                    current_col = tok_col + visible_len;
                } else {
                    // Token fully visible
                    let (_, bottom_padding) = self.render_token(tok, x, cursor.y - 1, positions)?;
                    max_bottom_padding = max_bottom_padding.max(bottom_padding);
                    current_col = tok_end;
                }
            }

            // Render right ellipsis
            if show_right_ellipsis {
                let ellipsis_col = visible_end - visible_start;
                self.put_str(
                    render_start_x + ellipsis_col,
                    cursor.y - 1,
                    "...",
                    layer::SYNTAX,
                    Style::default().with_dimmed(true),
                );
            }

            let new_y = cursor.y + max_bottom_padding;
            render_ruler_range(self, None, None, cursor, cursor.y..new_y, RulerKind::Dotted)?;
            cursor.y = new_y;
        }

        Ok(())
    }

    fn render_token(
        &mut self,
        tok: &ComputedToken,
        x: usize,
        y: usize,
        positions: &mut HashMap<Marker, Vec<(Point, usize)>>,
    ) -> std::io::Result<(usize, usize)> {
        let mut current_x = x;
        let mut padding_bottom = 0usize;

        // Apply left padding for inserted tokens
        if tok.kind == TokenKind::Inserted {
            if let Some(marker) = tok.markers.first() {
                let (left_pad, _) = marker.padding();
                if left_pad > 0 {
                    current_x = self.put_str(current_x, y, " ", layer::SYNTAX, Style::default());
                }
            }
        }

        let style = self.token_style(tok);
        let marker_point = Point::new(current_x, y);
        current_x = self.put_str(current_x, y, tok.text.as_str(), layer::SYNTAX, style);

        // Apply right padding for inserted tokens
        if tok.kind == TokenKind::Inserted {
            if let Some(marker) = tok.markers.first() {
                let (_, right_pad) = marker.padding();
                if right_pad > 0 {
                    current_x = self.put_str(current_x, y, " ", layer::SYNTAX, Style::default());
                }
            }
        }

        // Track position for each marker on this token
        for marker in &tok.markers {
            positions
                .entry(*marker)
                .or_insert(vec![])
                .push((marker_point, tok.text.len()));
            // Only track markers with messages and calculate padding for them
            if marker.message_idx().is_some() {
                // Calculate padding for markers with messages
                let total_padding = 1 /*arrow + markering*/ + 1 /*line*/;
                padding_bottom = padding_bottom.max(total_padding);
            } else {
                padding_bottom = padding_bottom.max(1);
            }
        }

        Ok((current_x, padding_bottom))
    }

    fn token_style(&self, tok: &ComputedToken) -> Style {
        match tok.kind {
            TokenKind::Marker => {
                // Find the highest-priority marker to determine color
                let dominant = tok.markers.iter().max_by_key(|m| m.weight()).unwrap();

                match dominant {
                    Marker::Primary { level, .. } | Marker::Secondary { level, .. } => {
                        Style::new().with_fg(Some(level.color())).with_bold(true)
                    }
                    Marker::Delete { is_replace, .. } => if *is_replace {
                        MessageType::Replaced
                    } else {
                        MessageType::Delete
                    }
                    .style()
                    .with_dimmed(true)
                    .with_strikethrough(true),
                    Marker::Insert { .. } => {
                        // Should not happen on existing tokens
                        Style::default()
                    }
                }
            }
            TokenKind::Inserted => Style::new().with_fg(Some(Color::Green)).with_bold(true),
            _ => tok.kind.to_style().unwrap_or(Style::default()),
        }
    }

    fn render_list(
        &mut self,
        list: Vec<(MessageType, usize, Option<Confidence>)>,
        strings: &[AnnotatedString],
        cursor: &mut CursorState,
        marker_x: usize,
        y: usize,
        old_marker_bboxs: &mut Vec<BBox>,
        already_rendered_message_list: &mut HashMap<(usize, MessageType), BBox>,
    ) -> std::io::Result<Option<(BBox, Style, u8)>> {
        let text_style = TextStyle::default();
        let marker = Point::new(marker_x, y);
        let container = BBox::new(
            Point::new(cursor.content_start as usize, marker.y()),
            Point::new(cursor.content_end as usize, Point::MAX),
        );

        let mut new_list: Vec<(usize, usize, Option<Confidence>)> = vec![];
        let mut max_width = 0usize;
        let mut max_height = 0usize;
        let list_size = list.iter().filter(|(_, id, _)| *id < strings.len()).count();
        if list_size == 0 {
            return Ok(None);
        }

        let is_single_message = list_size == 1;
        let padding = PaddingValue::axes(1, 2);

        for (l, id, confidence) in list {
            if id >= strings.len() {
                continue;
            }
            if let Some((_, bitmask, _)) = new_list.iter_mut().find(|(i, _, _)| *i == id) {
                *bitmask |= l as usize;
            } else {
                new_list.push((id, l as usize, confidence));
            }

            let tmp_width = MAX_MESSAGE_BOX_WIDTH - if is_single_message { 0 } else { 2 };
            let mut offset = (2 /*'[' and ']'*/ + 1 /*' '*/ + l.as_str().len() + 1/*bullet point*/)
                * (!is_single_message as usize);

            if let Some(c) = confidence {
                offset = c.as_str().len()
                    + if is_single_message {
                        2 /*': '*/
                    } else {
                        2 /*'(' and ')'*/
                    };
            }

            let (natural_width, natural_height) = Self::measure_text(
                &strings[id],
                tmp_width,
                text_style.with_start_offset(offset),
            );

            max_width = max_width.max(natural_width);
            max_height += natural_height;
        }

        let mut position = if max_width <= container.width() && max_height <= container.height() {
            Self::fit_position(marker, max_width, max_height, container)
        } else {
            marker
        };

        position = find_non_overlapping_position(
            old_marker_bboxs,
            position,
            max_width,
            max_height,
            container,
        );

        new_list.sort_by(|(_, _, a), (_, _, b)| match (*a, *b) {
            (Some(a), Some(b)) => b.cmp(&a),
            _ => std::cmp::Ordering::Equal,
        });

        if is_single_message {
            let (id, bitmask, confidence) = new_list[0];
            let level = MessageType::from(bitmask);
            if let Some(bbox) = already_rendered_message_list.get(&(id, level)).copied() {
                return Ok(Some((bbox, level.style(), level.z_offset())));
            }

            let message_bbox = BBox::new(
                position,
                Point::new(
                    (position.x() + max_width).min(container.max.x()),
                    Point::MAX,
                ),
            );
            let mut message = AnnotatedString::builder();
            if let Some(c) = confidence {
                message = message.styled(format!("{}: ", c.as_str()), c.style());
            }
            message = message.extend(strings[id].clone());

            let bbox = self.render_text_with_box(
                Some(level.as_str().into()),
                &message.build(),
                message_bbox,
                TextStyle::default(),
                layer::MESSAGE,
                padding,
                level.style().with_bold(true),
                Style::default(),
                Some(level.style()),
            );
            cursor.y = bbox.max.y() + 1;
            old_marker_bboxs.push(bbox);

            let old_cursor = *cursor;
            cursor.y = bbox.min.y();
            for _ in bbox.min.y()..bbox.max.y() + 1 {
                render_ruler(self, None, None, cursor, RulerKind::VerticalConnector)?;
            }
            *cursor = old_cursor;
            already_rendered_message_list.insert((id, level), bbox);
            return Ok(Some((bbox, level.style(), level.z_offset())));
        }

        let mut dominant: MessageType = MessageType::Note;

        let old_y = cursor.y;
        cursor.y = position.y();
        cursor.x = position.x();

        let outline_min = Point::new(cursor.x, cursor.y);

        cursor.x += padding.left();
        cursor.y += padding.top();

        let old_x = cursor.x;
        let mut max_x = cursor.x;

        for (id, bitmask, confidence) in new_list {
            cursor.x = old_x;

            let mut lvls: SmallVec<[MessageType; 6]> =
                MessageType::iter_from_bitmask(bitmask).collect();
            lvls.sort();
            let current_dominant = lvls.pop().unwrap();
            if dominant < current_dominant {
                dominant = current_dominant;
            }

            let dominant_style = current_dominant.style();
            cursor.x = self.put_str(
                cursor.x,
                cursor.y,
                &format!("{} ", list_charset::CIRCLE),
                layer::MESSAGE,
                dominant_style.clone(),
            );

            let mut message = AnnotatedString::builder();
            message = message.styled(
                format!("[{}", current_dominant.as_str()),
                dominant_style.clone(),
            );

            if let Some(c) = confidence {
                message = message
                    .styled(format!("({})", c.as_str()), c.style())
                    .styled("] ", dominant_style);
            } else {
                message = message.styled("] ", dominant_style);
            }

            message = message.extend(strings[id].clone()).plain(" ");

            if !lvls.is_empty() {
                for l in lvls {
                    message = message.styled(format!("{}", list_charset::SQUARE), l.style());
                }
            }

            let msg_container = BBox::new(
                Point::new(cursor.x, cursor.y),
                Point::new(
                    cursor.x + MAX_MESSAGE_BOX_WIDTH - padding.horizontal(),
                    Point::MAX,
                ),
            );

            let rendered = self.render_text(
                &message.build(),
                msg_container,
                text_style,
                layer::MESSAGE,
                Style::default(),
            );

            max_x = max_x.max(rendered.max.x());
            cursor.y = rendered.max.y() + 1;
        }
        cursor.y -= 1;

        max_x += padding.right();
        cursor.y += padding.bottom();
        let outline_max = Point::new(max_x, cursor.y);
        cursor.y = cursor.y.max(old_y);

        let outline_bbox = BBox::new(outline_min, outline_max);
        let border_style = dominant.style();
        let z_index = layer::MESSAGE;

        // Render top
        for x in outline_bbox.min.x()..outline_bbox.max.x() {
            self.put(
                x,
                outline_bbox.min.y(),
                box_charset::HORIZONTAL,
                z_index,
                border_style.clone(),
            );
        }

        // Render left
        for y in outline_bbox.min.y()..outline_bbox.max.y() {
            self.put(
                outline_bbox.min.x(),
                y,
                box_charset::VERTICAL,
                z_index,
                border_style.clone(),
            );
        }

        // Render bottom
        for x in outline_bbox.min.x()..outline_bbox.max.x() {
            self.put(
                x,
                outline_bbox.max.y(),
                box_charset::HORIZONTAL,
                z_index,
                border_style.clone(),
            );
        }

        // Render right
        for y in outline_bbox.min.y()..outline_bbox.max.y() {
            self.put(
                outline_bbox.max.x(),
                y,
                box_charset::VERTICAL,
                z_index,
                border_style.clone(),
            );
        }

        // Render corners
        self.put(
            outline_bbox.min.x(),
            outline_bbox.min.y(),
            box_charset::TOP_LEFT_CORNER,
            z_index,
            border_style.clone(),
        );
        self.put(
            outline_bbox.max.x(),
            outline_bbox.min.y(),
            box_charset::TOP_RIGHT_CORNER,
            z_index,
            border_style.clone(),
        );
        self.put(
            outline_bbox.max.x(),
            outline_bbox.max.y(),
            box_charset::BOTTOM_RIGHT_CORNER,
            z_index,
            border_style.clone(),
        );
        self.put(
            outline_bbox.min.x(),
            outline_bbox.max.y(),
            box_charset::BOTTOM_LEFT_CORNER,
            z_index,
            border_style.clone(),
        );

        old_marker_bboxs.push(outline_bbox);

        cursor.y += 1;

        let old_cursor = *cursor;
        cursor.y = outline_min.y();

        for _ in outline_min.y()..old_cursor.y {
            render_ruler(self, None, None, cursor, RulerKind::VerticalConnector)?;
        }

        *cursor = old_cursor;
        return Ok(Some((outline_bbox, border_style, dominant.z_offset())));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Direction {
    Up,
    Down,
    Left,
    Right,
}

impl Direction {
    fn all() -> [Direction; 4] {
        [
            Direction::Up,
            Direction::Down,
            Direction::Left,
            Direction::Right,
        ]
    }

    fn apply(&self, p: Point) -> Option<Point> {
        match self {
            Direction::Up if p.y() > 0 => Some(Point::new(p.x(), p.y() - 1)),
            Direction::Down => Some(Point::new(p.x(), p.y() + 1)),
            Direction::Left if p.x() > 0 => Some(Point::new(p.x() - 1, p.y())),
            Direction::Right => Some(Point::new(p.x() + 1, p.y())),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PathState {
    f_cost: usize, // g_cost + heuristic (for heap ordering)
    g_cost: usize, // actual cost from start
    position: Point,
    direction: Option<Direction>,
}

impl Ord for PathState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_cost
            .cmp(&self.f_cost) // Min-heap based on f_cost
            .then_with(|| self.position.y().cmp(&other.position.y()))
            .then_with(|| self.position.x().cmp(&other.position.x()))
    }
}

impl PartialOrd for PathState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn manhattan_distance(a: Point, b: Point) -> usize {
    let dx = if a.x() > b.x() {
        a.x() - b.x()
    } else {
        b.x() - a.x()
    };
    let dy = if a.y() > b.y() {
        a.y() - b.y()
    } else {
        b.y() - a.y()
    };
    dx + dy
}

fn find_path(
    term: &mut Terminal,
    message: BBox,
    marker: Point,
    container: BBox,
    z_offset: u8,
) -> (Point, Vec<Direction>) {
    // Find path between message and marker using Dijkstra.
    // - Costs:
    //      1. Intersection => 100
    //      2. Turn => 50
    // - Need to find paths from four side and get the min cost path.
    // - Cannot write to non-empty cell except overwritting path.
    let center = message.center();
    let sides = [
        // Left side
        Point::new(message.min.x().saturating_sub(1), message.min.y() + 1), // Left Top
        Point::new(message.min.x().saturating_sub(1), center.y()),          // Left Center
        Point::new(
            message.min.x().saturating_sub(1),
            message.max.y().saturating_sub(1),
        ), // Left Bottom
        // Top side
        Point::new(message.min.x() + 1, message.min.y().saturating_sub(1)), // Top Left
        Point::new(center.x(), message.min.y().saturating_sub(1)),          // Top Center
        Point::new(
            message.max.x().saturating_sub(1),
            message.min.y().saturating_sub(1),
        ), // Top Right
        // Right side
        Point::new(message.max.x() + 1, message.min.y() + 1), // Right Top
        Point::new(message.max.x() + 1, center.y()),          // Right Center
        Point::new(message.max.x() + 1, message.max.y().saturating_sub(1)), // Right Bottom
        // Bottom side
        Point::new(message.min.x() + 1, message.max.y() + 1), // Bottom Left
        Point::new(center.x(), message.max.y() + 1),          // Bottom Center
        Point::new(message.max.x().saturating_sub(1), message.max.y() + 1), // Bottom Right
    ];

    // Remove duplicates and invalid points
    let mut valid_sides = Vec::new();
    let mut seen = HashSet::new();

    for &start in &sides {
        // Skip if we've seen this point
        if seen.contains(&start) {
            continue;
        }

        // Skip if out of bounds
        if !container.contains_point(start) {
            continue;
        }

        // Skip if not writable
        if !can_write_path(
            term,
            start.x(),
            start.y(),
            container.min.x(),
            container.max.x(),
        ) {
            continue;
        }

        seen.insert(start);
        valid_sides.push(start);
    }

    let mut best_path = Vec::new();
    let mut best_cost = usize::MAX;
    let mut best_start = sides[0];

    // Try pathfinding from each side
    for &start in &sides {
        if let Some((path, cost)) = dijkstra_path(term, start, marker, container, z_offset) {
            if cost < best_cost {
                best_cost = cost;
                best_path = path;
                best_start = start;
            }
        }
    }

    (best_start, best_path)
}

/// Returns if intersection will occured when a new path overwrites with different dirction.
/// Returns false if:
///     1. if it's not part of line/path.
///     2. if cell does points in the same direction
fn path_cost(term: &Terminal, col: usize, row: usize, dir: Direction, z_offset: u8) -> usize {
    let Some(cell) = term.get(col, row) else {
        return 100;
    };

    // Calculate relative z-index (0-9 for LINE layers)
    let z = cell.z_index as i32 - layer::LINE as i32;
    if z >= 10 || z < 0 {
        // Not a line layer - high cost
        return 100;
    }

    let is_same_direction = cell.c
        == match dir {
            Direction::Up | Direction::Down => line_charset::VERTICAL,
            Direction::Left | Direction::Right => line_charset::HORIZONTAL,
        };

    // Check if this path has the same z_offset (same "color")
    let is_same_color = z as u8 == z_offset;

    match (is_same_direction, is_same_color) {
        (true, true) => 1, // Same color, same direction: cheap reuse
        _ => 100,
    }
}

fn can_write_path(term: &Terminal, col: usize, row: usize, min_col: usize, max_col: usize) -> bool {
    let Some(cell) = term.get(col, row) else {
        return false;
    };

    let z = cell.z_index as i32 - layer::LINE as i32;

    // Can write if empty or already a line (LINE + 0-9)
    if cell.is_empty() || (z >= 0 && z < 10) {
        return true;
    }

    // Special case: can write in whitespace if surrounded by whitespace
    if cell.c == ' ' {
        if col <= min_col || col + 1 >= max_col {
            return true;
        }

        let left = term.get(col - 1, row).unwrap();
        let right = term.get(col + 1, row).unwrap();
        return left.c == ' ' && right.c == ' ';
    }

    false
}

fn dijkstra_path(
    term: &Terminal,
    start: Point,
    goal: Point,
    container: BBox,
    z_offset: u8,
) -> Option<(Vec<Direction>, usize)> {
    let mut heap = BinaryHeap::new();
    let mut dist: HashMap<Point, usize> = HashMap::new();
    let mut prev: HashMap<Point, (Point, Direction)> = HashMap::new();

    dist.insert(start, 0);

    // Start from the start point in all four directions
    for dir in Direction::all() {
        if let Some(next_pos) = dir.apply(start) {
            if !container.contains_point(next_pos) {
                continue;
            }

            // Check if we can traverse this cell
            if !can_write_path(
                term,
                next_pos.x(),
                next_pos.y(),
                container.min.x(),
                container.max.x(),
            ) {
                continue; // Cell is blocked, skip
            }

            let g_cost = path_cost(term, next_pos.x(), next_pos.y(), dir, z_offset) + 1;
            let h_cost = manhattan_distance(next_pos, goal) * 5;
            let f_cost = g_cost + h_cost;

            heap.push(PathState {
                f_cost,
                g_cost,
                position: next_pos,
                direction: Some(dir),
            });
            dist.insert(next_pos, g_cost);
            prev.insert(next_pos, (start, dir));
            break;
        }
    }

    while let Some(PathState {
        f_cost: _,
        g_cost,
        position,
        direction,
    }) = heap.pop()
    {
        // Reached goal
        if position == goal {
            // Reconstruct path as directions
            let mut directions = Vec::new();
            let mut current = position;

            while current != start {
                if let Some(&(prev_pos, dir)) = prev.get(&current) {
                    directions.push(dir);
                    current = prev_pos;
                } else {
                    break;
                }
            }

            directions.reverse();
            return Some((directions, g_cost));
        }

        // Skip if we've already found a better path to this position
        if let Some(&d) = dist.get(&position) {
            if g_cost > d {
                continue;
            }
        }

        // Explore neighbors
        for new_dir in Direction::all() {
            if let Some(next_pos) = new_dir.apply(position) {
                // Check bounds
                if !container.contains_point(next_pos) {
                    continue;
                }

                // Check if we can traverse this cell
                if !can_write_path(
                    term,
                    next_pos.x(),
                    next_pos.y(),
                    container.min.x(),
                    container.max.x(),
                ) {
                    continue;
                }

                // Base cost for traversing this cell
                let base_cost = path_cost(term, next_pos.x(), next_pos.y(), new_dir, z_offset);
                let mut next_g_cost = g_cost + base_cost + 1;

                // Turn cost
                if let Some(prev_dir) = direction {
                    if prev_dir != new_dir {
                        next_g_cost += 2;
                    }
                }

                // Update if this is a better path
                let current_dist = dist.get(&next_pos).copied().unwrap_or(usize::MAX);
                if next_g_cost < current_dist {
                    dist.insert(next_pos, next_g_cost);
                    prev.insert(next_pos, (position, new_dir));

                    let h_cost = manhattan_distance(next_pos, goal) * 5;
                    let f_cost = next_g_cost + h_cost;

                    heap.push(PathState {
                        f_cost,
                        g_cost: next_g_cost,
                        position: next_pos,
                        direction: Some(new_dir),
                    });
                }
            }
        }
    }

    // Path not found
    None
}

impl Terminal {
    fn render_path(
        &mut self,
        message: BBox,
        marker: Point,
        style: Style,
        z_offset: u8,
        container: BBox,
    ) -> std::io::Result<()> {
        let (message_position, dirs) = find_path(self, message, marker, container, z_offset);
        let marker_joint = match dirs.last() {
            Some(Direction::Right) => line_charset::BOTTOM_RIGHT_CORNER,
            Some(Direction::Left) => line_charset::BOTTOM_LEFT_CORNER,
            Some(_) => line_charset::VERTICAL,
            _ => return Ok(()),
        };
        let z_index = layer::LINE + z_offset;
        self.put(marker.x(), marker.y(), marker_joint, z_index, style.clone());

        // Detect from which side the message position coming from.
        let from_side = if message_position.x() < message.min.x() {
            Direction::Left
        } else if message_position.x() > message.max.x() {
            Direction::Right
        } else if message_position.y() < message.min.y() {
            Direction::Up
        } else if message_position.y() > message.max.y() {
            Direction::Down
        } else {
            Direction::Right
        };

        let get_turn_char = |prev, dir| match (prev, dir) {
            (Direction::Up, Direction::Left) => line_charset::TOP_RIGHT_CORNER,
            (Direction::Up, Direction::Right) => line_charset::TOP_LEFT_CORNER,
            (Direction::Down, Direction::Left) => line_charset::BOTTOM_RIGHT_CORNER,
            (Direction::Down, Direction::Right) => line_charset::BOTTOM_LEFT_CORNER,
            (Direction::Left, Direction::Up) => line_charset::BOTTOM_LEFT_CORNER,
            (Direction::Left, Direction::Down) => line_charset::TOP_LEFT_CORNER,
            (Direction::Right, Direction::Up) => line_charset::BOTTOM_RIGHT_CORNER,
            (Direction::Right, Direction::Down) => line_charset::TOP_RIGHT_CORNER,
            _ => match dir {
                Direction::Up | Direction::Down => line_charset::VERTICAL,
                Direction::Left | Direction::Right => line_charset::HORIZONTAL,
            },
        };

        match from_side {
            Direction::Up => self.put(
                message_position.x(),
                message.min.y(),
                box_charset::TOP_CONNECTOR,
                layer::CONNECTOR,
                style.clone(),
            ),
            Direction::Down => self.put(
                message_position.x(),
                message.max.y(),
                box_charset::BOTTOM_CONNECTOR,
                layer::CONNECTOR,
                style.clone(),
            ),
            Direction::Left => self.put(
                message.min.x(),
                message_position.y(),
                box_charset::LEFT_CONNECTOR,
                layer::CONNECTOR,
                style.clone(),
            ),
            Direction::Right => self.put(
                message.max.x(),
                message_position.y(),
                box_charset::RIGHT_CONNECTOR,
                layer::CONNECTOR,
                style.clone(),
            ),
        }

        if let Some(first_dir) = dirs.first().copied() {
            let message_joint = get_turn_char(from_side, first_dir);
            self.put(
                message_position.x(),
                message_position.y(),
                message_joint,
                z_index,
                style.clone(),
            );
        }

        // Render the path between message_position and marker
        let mut current = message_position;
        let mut prev_dir: Option<Direction> = None;

        for (i, &dir) in dirs.iter().enumerate() {
            if let Some(next) = dir.apply(current) {
                // Skip first position (already handled as message_joint)
                if i > 0 {
                    let ch = if let Some(prev) = prev_dir {
                        if prev != dir {
                            // Direction changed - corner
                            get_turn_char(prev, dir)
                        } else {
                            // Same direction - straight line
                            match dir {
                                Direction::Up | Direction::Down => line_charset::VERTICAL,
                                Direction::Left | Direction::Right => line_charset::HORIZONTAL,
                            }
                        }
                    } else {
                        // First segment
                        match dir {
                            Direction::Up | Direction::Down => line_charset::VERTICAL,
                            Direction::Left | Direction::Right => line_charset::HORIZONTAL,
                        }
                    };

                    self.put(current.x(), current.y(), ch, z_index, style.clone());
                }

                prev_dir = Some(dir);
                current = next;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::render_diagnostic;
    use crate::basic::{Diagnostic, Label, Level};
    use crate::location::{Location, TokenKind};
    use crate::renderer::terminal::Terminal;
    use crate::span::Span;

    /// Render a Diagnostic to plain text (no color).
    fn render_to_string(d: Diagnostic) -> String {
        let mut term = Terminal::with_width(80);
        render_diagnostic(&mut term, d).unwrap();
        let mut buf = termcolor::Buffer::no_color();
        term.flush(&mut buf).unwrap();
        String::from_utf8(buf.into_inner()).unwrap()
    }

    /// The primary (error) line must render before an earlier-line secondary
    /// (e.g. a "first defined here" note), regardless of source order.
    #[test]
    fn primary_line_renders_before_earlier_secondary() {
        // line 1 holds `alpha` (the secondary), line 5 holds `beta` (primary).
        let line1 = Location::builder("t.dl", 1, 0)
            .with_token("alpha", 0, TokenKind::Plain)
            .build();
        let line5 = Location::builder("t.dl", 5, 20)
            .with_token("beta", 20, TokenKind::Plain)
            .build();

        let mut d = Diagnostic::default();
        d.lines.push(line1);
        d.lines.push(line5);
        d.labels
            .push(Label::primary(Some(Span::from_size(20, 4)), "redefinition", Level::Error));
        d.labels
            .push(Label::secondary(Some(Span::from_size(0, 5)), "first defined here", Level::Note));

        let out = render_to_string(d);
        let beta = out.find("beta").expect("primary line rendered");
        let alpha = out.find("alpha").expect("secondary line rendered");
        assert!(
            beta < alpha,
            "primary line (5/`beta`) must render before earlier secondary (1/`alpha`):\n{out}"
        );
    }
}
