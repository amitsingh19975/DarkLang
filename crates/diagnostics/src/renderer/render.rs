use std::{
    cmp::Ordering,
    collections::{BTreeSet, BinaryHeap, HashMap, HashSet},
    ops::{Range, RangeBounds},
};

use super::source::normalize_newlines;
use super::{
    character_set::{arrow_charset, box_charset, line_charset, list_charset, ruler_charset},
    display,
    fix_preview::{location_text, preview_fix_block, resolve_edit},
    padding::PaddingValue,
    point::Point,
    style::{Color, Style},
    terminal::{Terminal, layer},
    text_render::TextStyle,
};
use crate::config::{DiffStyle, Layout};
use crate::{
    annotated_string::AnnotatedString,
    basic::{
        Applicability, Confidence, Diagnostic, Edit, Fix, Label, LabelGroupId, LabelRelation,
        LabelRole, Level,
    },
    location::{Location, Token, TokenKind},
    renderer::bbox::BBox,
    span::Span,
};
use dark_lang_adt::immutable_str::ImmutableStr;
use smallvec::{SmallVec, smallvec};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CursorState {
    x: usize,
    y: usize,
    ruler_start: u16,
    ruler_end: u16,
    content_start: u16,
    content_end: u16,
    number_width: u16,
    /// Every marked line gets a blank row under its marker row (the Tagged body).
    airy: bool,
    /// More follows the code block (a fix, a note, help): the legend's spine must not close.
    more_below: bool,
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
            for seg in code {
                let s = term
                    .theme
                    .resolve(seg.annotation)
                    .unwrap_or_else(|| style.clone());
                cursor.x = term.put_str(cursor.x, cursor.y, seg.text, layer::HEADER, s);
            }
            term.put(cursor.x, cursor.y, ']', layer::HEADER, style.clone());
            cursor.x += 1;
        }
    }

    term.put(cursor.x, cursor.y, ':', layer::HEADER, style);
    cursor.x += 2;

    // The header message wraps in full — never truncated. Capping it would drop
    // text from long messages (and append a misleading `…`).
    let bbox = term.render_text(
        &label.message,
        BBox::new(
            Point::new(cursor.x, cursor.y),
            Point::new(term.cols(), Point::MAX),
        ),
        TextStyle::default().with_trim_prefix(true),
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

    let connector_style = Style::new()
        .with_fg(Some(super::style::Color::Magenta))
        .with_bold(true);
    term.put(
        cursor.x,
        cursor.y,
        box_charset::RIGHT_CONNECTOR,
        layer::CONNECTOR,
        connector_style.clone(),
    );
    cursor.x += 1;
    while cursor.x < cursor.content_start as usize {
        term.put(
            cursor.x,
            cursor.y,
            box_charset::HORIZONTAL,
            layer::CONNECTOR,
            connector_style.clone(),
        );
        cursor.x += 1;
    }

    cursor.x = term.put_str(
        cursor.x,
        cursor.y,
        &ruler_charset::LEFT_BRACKET.to_string(),
        layer::HEADER,
        connector_style.clone(),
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
        connector_style.clone(),
    );

    cursor.move_to_ruler_end();
    term.put_str(
        cursor.x,
        cursor.y + 1,
        &format!("{}", ruler_charset::VERTICAL),
        layer::HEADER,
        connector_style,
    );
    cursor.y += 2;
    Ok(())
}

const EXTRA_PADDING: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum RulerKind {
    VerticalConnector,
    Dotted,
}

impl From<RulerKind> for char {
    fn from(value: RulerKind) -> Self {
        match value {
            RulerKind::VerticalConnector => ruler_charset::VERTICAL,
            RulerKind::Dotted => ruler_charset::DOTTED_VERTICAL,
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
    let primary = match d.labels.iter().find(|label| label.is_primary).cloned() {
        Some(label) => label,
        None => return Ok(()),
    };

    let primary_span = primary.span;

    // Byte offset of the primary label, used to render its line first.
    let primary_start = primary.span.map(|s| s.start());

    // Take the ownership of the vector so we can consume it.
    let mut tmp = std::mem::take(&mut d.lines);
    let mut current_filename = ImmutableStr::default();
    for line in &mut tmp {
        if line.filename.is_empty() {
            line.filename = current_filename.clone();
        } else {
            current_filename = line.filename.clone();
        }
    }
    let anchor_lines: Vec<(ImmutableStr, u32)> = tmp
        .iter()
        .filter(|line| {
            d.labels.iter().any(|label| {
                label
                    .source
                    .as_ref()
                    .is_none_or(|source| source == &line.filename)
                    && label.span.is_some_and(|span| {
                        line.span().intersects(&span)
                            || line.span().contains(&span)
                            || span.contains(&line.span())
                    })
            }) || d.fixit.iter().any(|fix| {
                fix.edits().any(|edit| {
                    let span = edit.span();
                    line.span().intersects(&span)
                        || line.span().contains(&span)
                        || span.contains(&line.span())
                })
            })
        })
        .map(|line| (line.filename.clone(), line.line))
        .collect();
    if !anchor_lines.is_empty() {
        let context = term.context_lines();
        tmp.retain(|line| {
            anchor_lines.iter().any(|(source, anchor)| {
                source == &line.filename && line.line.abs_diff(*anchor) <= context
            })
        });
    }
    let primary_filename = primary
        .source
        .clone()
        .or_else(|| {
            primary.span.and_then(|span| {
                tmp.iter()
                    .find(|line| line.span().contains(&span))
                    .map(|line| line.filename.clone())
            })
        })
        .unwrap_or_default();
    tmp.sort_by(|left, right| {
        (left.filename != primary_filename)
            .cmp(&(right.filename != primary_filename))
            .then_with(|| left.filename.as_str().cmp(right.filename.as_str()))
            .then_with(|| left.line_caret.cmp(&right.line_caret))
    });

    // Always render the primary (error) line first, then the remaining lines in
    // source order. Without this, an earlier-line secondary (e.g. a "first
    // defined here" note) would print above the error itself.
    //
    // A declared sequence is the exception: its steps must read top-to-bottom in
    // source order, so the timeline numbering follows the source, not the error.
    let is_sequence = d
        .labels
        .iter()
        .any(|label| label.relation() == LabelRelation::SequenceStep);
    let primary_line = primary_start.and_then(|ps| {
        tmp.iter()
            .rev()
            .find(|l| l.filename == primary_filename && (l.line_caret as usize) <= ps)
            .map(|l| l.line)
    });
    if let Some(pl) = primary_line
        && !is_sequence
    {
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
        airy: false,
        more_below: false,
    };

    render_header(term, &d, &primary, &mut cursor)?;

    let preview_lines = lines.clone();
    let labels: SmallVec<_> = std::mem::take(&mut d.labels);
    let grouped_labels: SmallVec<[Label; 2]> = labels
        .iter()
        .filter(|label| label.relation == LabelRelation::GroupChild)
        .cloned()
        .collect();
    let mut marker_labels = labels;
    for label in &mut marker_labels {
        if label.relation == LabelRelation::GroupChild {
            label.message.clear();
        }
    }
    let fixit: Vec<_> = std::mem::take(&mut d.fixit);
    // Fixes are rendered independently from immutable source text. Mixing
    // inserted and deleted tokens into the marker stream corrupts replacements
    // and makes alternative suggestions interfere with each other.
    let body = resolve_body_layout(term.layout(), &marker_labels, &lines);

    // A primary span covering ≥2 lines becomes a left-gutter bracket instead of
    // a caret on every line. Strip its per-line markers so those lines render
    // consecutively (no empty underline-padding rows); the bracket is drawn from
    // the line rows in `render_content`.
    let bracket: Option<(u32, u32, Level)> = primary_span.and_then(|span| {
        // The primary's file: its own source, else the first line it intersects
        // (a multi-line span is contained by no single line, so `primary_filename`
        // is empty here).
        let file = primary.source.clone().or_else(|| {
            lines
                .iter()
                .find(|line| line.span().intersects(&span))
                .map(|line| line.filename.clone())
        })?;
        let mut nums: Vec<u32> = lines
            .iter()
            .filter(|line| line.filename == file && line.span().intersects(&span))
            .map(|line| line.line)
            .collect();
        nums.sort_unstable();
        nums.dedup();
        (nums.len() >= 2).then(|| (nums[0], *nums.last().unwrap(), primary.level))
    });
    if bracket.is_some() {
        marker_labels.retain(|label| !label.is_primary);
    }

    let (lines, strings) = compute_markers(lines, marker_labels);
    if lines.is_empty() {
        return Ok(());
    }

    let mut line_number = lines[0].line;
    let mut col_number = lines[0].col();

    'outer: for line in lines.iter() {
        let mut byte_end = line.line_caret as usize;
        let mut display_end = 0usize;
        for t in &line.tokens {
            let byte_start = t.caret as usize;
            let display_column = display_end + byte_start.saturating_sub(byte_end);
            for m in &t.markers {
                match m {
                    Marker::Primary { .. } => {
                        line_number = line.line;
                        col_number = display_column as u32 + 1;
                        break 'outer;
                    }
                    _ => {}
                }
            }
            if t.kind != TokenKind::Inserted {
                byte_end = byte_start + t.text.len();
            }
            display_end =
                display_column + display::width(t.text.as_str(), display_column, term.tab_width());
        }
    }

    render_filename(
        term,
        &mut cursor,
        lines[0].filename.as_str(),
        line_number,
        col_number,
    )?;

    let has_orphans = !d.notes.is_empty() || !d.help.is_empty();
    cursor.more_below = !fixit.is_empty() || has_orphans || !grouped_labels.is_empty();
    render_content(term, lines, strings, body, bracket, &mut cursor)?;
    cursor.more_below = false;

    render_annotation_groups(
        term,
        &grouped_labels,
        !fixit.is_empty() || has_orphans,
        &mut cursor,
    )?;
    render_fix_previews(
        term,
        &preview_lines,
        &fixit,
        primary_span,
        has_orphans,
        &mut cursor,
    )?;

    render_orphan_content(
        term,
        std::mem::take(&mut d.notes),
        std::mem::take(&mut d.help),
        &mut cursor,
    )
}

fn render_annotation_groups(
    term: &mut Terminal,
    labels: &[Label],
    has_following_content: bool,
    cursor: &mut CursorState,
) -> std::io::Result<()> {
    let mut groups: Vec<(LabelGroupId, Vec<&Label>)> = Vec::new();
    for label in labels {
        let Some(id) = label.group else { continue };
        if let Some((_, children)) = groups.iter_mut().find(|(group, _)| *group == id) {
            children.push(label);
        } else {
            groups.push((id, vec![label]));
        }
    }

    let total_children: usize = groups.iter().map(|(_, children)| children.len()).sum();
    let mut rendered = 0usize;
    for (_, children) in groups {
        for child in children {
            rendered += 1;
            let continues = rendered < total_children || has_following_content;
            let row = cursor.y;
            let style = Style::default().with_fg(Some(child.level.color()));
            term.put(
                cursor.ruler_end as usize,
                row,
                if continues {
                    box_charset::RIGHT_CONNECTOR
                } else {
                    box_charset::BOTTOM_LEFT_CORNER
                },
                layer::CONNECTOR,
                style.clone(),
            );
            for x in cursor.ruler_end as usize + 1..cursor.content_start as usize {
                term.put(
                    x,
                    row,
                    box_charset::HORIZONTAL,
                    layer::CONNECTOR,
                    style.clone(),
                );
            }
            let bounds = BBox::new(
                Point::new(cursor.content_start as usize + 1, row),
                Point::new(cursor.content_end as usize, Point::MAX),
            );
            let bbox = term.render_text(
                &child.message,
                bounds,
                TextStyle::default(),
                layer::MESSAGE,
                style,
            );
            if continues {
                for y in row + 1..=bbox.max.y() {
                    term.put(
                        cursor.ruler_end as usize,
                        y,
                        box_charset::VERTICAL,
                        layer::CONNECTOR,
                        Style::default(),
                    );
                }
            }
            cursor.y = bbox.max.y() + 1;
        }
    }
    Ok(())
}

/// A collapsed run of diff rows: `⋮  (N lines)`.
fn render_diff_ellipsis(term: &mut Terminal, cursor: &mut CursorState, hidden: usize) {
    let row = cursor.y;
    let style = Style::default().with_dimmed(true);
    term.put(
        cursor.ruler_end as usize,
        row,
        '┃',
        layer::MESSAGE,
        style.clone(),
    );
    term.put_str(
        cursor.content_start as usize + 1,
        row,
        &format!("⋮  ({hidden} lines)"),
        layer::MESSAGE,
        style,
    );
    cursor.y += 1;
}

/// Render one side (`−` or `+`) of a diff, collapsing the middle of a tall run
/// to `⋮  (N lines)` so a large edit doesn't dump dozens of rows.
fn render_diff_side(
    term: &mut Terminal,
    cursor: &mut CursorState,
    rows: &[(u32, String)],
    sign: char,
    added: bool,
) {
    const HEAD: usize = 3;
    const TAIL: usize = 2;
    if rows.len() <= HEAD + TAIL + 2 {
        for (line, text) in rows {
            render_diff_row(term, cursor, *line, sign, text, added);
        }
        return;
    }
    for (line, text) in &rows[..HEAD] {
        render_diff_row(term, cursor, *line, sign, text, added);
    }
    render_diff_ellipsis(term, cursor, rows.len() - HEAD - TAIL);
    for (line, text) in &rows[rows.len() - TAIL..] {
        render_diff_row(term, cursor, *line, sign, text, added);
    }
}

/// Render a before/after diff block: window wide rows around the edit, then draw
/// each side with the tall-run cap.
fn render_diff_block(
    term: &mut Terminal,
    cursor: &mut CursorState,
    before: &[(u32, String)],
    after: &[(u32, String)],
) {
    let avail = term
        .cols()
        .saturating_sub(cursor.content_start as usize + 2);
    let (before, after) = window_diff_rows(before, after, avail);
    render_diff_side(term, cursor, &before, '−', false);
    render_diff_side(term, cursor, &after, '+', true);
}

fn render_fix_previews(
    term: &mut Terminal,
    lines: &[Location],
    fixes: &[Fix],
    primary: Option<Span>,
    has_orphans: bool,
    cursor: &mut CursorState,
) -> std::io::Result<()> {
    // Two or more compact `old → new` fixes pack into a single `Fix` box so the
    // label isn't repeated per row.
    if fixes.len() >= 2 && term.diff_style() != DiffStyle::Full {
        let mut rows: Vec<(&Fix, String, String)> = Vec::with_capacity(fixes.len());
        for fix in fixes {
            match preview_inline_replace(lines, fix, primary) {
                Some((old, new)) => rows.push((fix, old, new)),
                None => {
                    rows.clear();
                    break;
                }
            }
        }
        if rows.len() == fixes.len() {
            return render_fix_list_box(term, cursor, &rows, has_orphans);
        }
    }

    for (index, fix) in fixes.iter().enumerate() {
        let continues = index + 1 < fixes.len() || has_orphans;
        let qualified_sources: BTreeSet<&str> = fix
            .source_edits()
            .iter()
            .filter_map(|edit| edit.source())
            .collect();
        if !qualified_sources.is_empty() {
            let mut rendered = false;
            for source in qualified_sources {
                let mut source_fix = Fix::new(None::<AnnotatedString>, fix.confidence)
                    .with_applicability(fix.applicability);
                for source_edit in fix.source_edits() {
                    if source_edit.source() == Some(source) {
                        source_fix = source_fix.with_edit(source_edit.edit().clone());
                    }
                }
                let source_lines: Vec<Location> = lines
                    .iter()
                    .filter(|line| line.filename.as_str() == source)
                    .cloned()
                    .collect();
                if let Some(preview) = preview_fix_block(&source_lines, &source_fix, None) {
                    render_diff_source(term, cursor, source);
                    render_diff_block(term, cursor, &preview.before, &preview.after);
                    rendered = true;
                }
            }
            if rendered {
                render_fix_description(term, cursor, fix, continues)?;
            }
            continue;
        }
        if term.diff_style() != DiffStyle::Full
            && let Some((line, column, insertion)) = preview_inline_insert(lines, fix, primary)
        {
            if column + UnicodeWidthStr::width(insertion.as_str()) + 3
                <= cursor.content_end.saturating_sub(cursor.content_start) as usize
            {
                render_inline_insert(term, cursor, line.line, column, &insertion)?;
                render_fix_description(term, cursor, fix, continues)?;
                continue;
            }
        }

        // Small single-line replace/delete → compact `old → new` transform on a
        // single connector row (description + confidence folded in, no box).
        if term.diff_style() != DiffStyle::Full
            && let Some((old, new)) = preview_inline_replace(lines, fix, primary)
        {
            render_inline_transform(term, cursor, fix, &old, &new, continues)?;
            continue;
        }

        let Some(preview) = preview_fix_block(lines, fix, primary) else {
            continue;
        };

        // Window wide rows (edit stays in view), then cap tall runs with `⋮`.
        render_diff_block(term, cursor, &preview.before, &preview.after);
        render_fix_description(term, cursor, fix, continues)?;
    }
    Ok(())
}

fn render_fix_description(
    term: &mut Terminal,
    cursor: &mut CursorState,
    fix: &Fix,
    continues: bool,
) -> std::io::Result<()> {
    let Some(description) = &fix.description else {
        return Ok(());
    };
    if description.is_empty() {
        return Ok(());
    }

    let color = Color::Green;
    let style = Style::default().with_fg(Some(color));
    term.put(
        cursor.ruler_end as usize,
        cursor.y,
        box_charset::VERTICAL,
        layer::CONNECTOR,
        style.clone(),
    );
    cursor.y += 1;
    let y = cursor.y;
    let content = BBox::new(
        Point::new(cursor.content_start as usize, y),
        Point::new(cursor.content_end as usize, Point::MAX),
    );
    let bbox = term.render_text_with_box(
        Some(
            match fix.applicability {
                Applicability::HasPlaceholders => "Template",
                Applicability::MaybeIncorrect if fix.confidence == Confidence::VeryHigh => {
                    "Suggested"
                }
                _ => fix.confidence.as_str(),
            }
            .into(),
        ),
        description,
        content,
        TextStyle::default(),
        layer::MESSAGE,
        PaddingValue::axes(1, 2),
        style.clone().with_bold(true),
        Style::default(),
        Some(style.clone()),
    );

    let branch_row = (bbox.min.y() + bbox.max.y()) / 2;
    for row in y..branch_row {
        term.put(
            cursor.ruler_end as usize,
            row,
            box_charset::VERTICAL,
            layer::CONNECTOR,
            style.clone(),
        );
    }
    term.put(
        cursor.ruler_end as usize,
        branch_row,
        if continues {
            box_charset::RIGHT_CONNECTOR
        } else {
            box_charset::BOTTOM_LEFT_CORNER
        },
        layer::CONNECTOR,
        style.clone(),
    );
    for x in cursor.ruler_end as usize + 1..bbox.min.x() {
        term.put(
            x,
            branch_row,
            box_charset::HORIZONTAL,
            layer::CONNECTOR,
            style.clone(),
        );
    }
    term.put(
        bbox.min.x(),
        branch_row,
        box_charset::LEFT_CONNECTOR,
        layer::MESSAGE,
        style.clone(),
    );
    if continues {
        for row in branch_row + 1..=bbox.max.y() {
            term.put(
                cursor.ruler_end as usize,
                row,
                box_charset::VERTICAL,
                layer::CONNECTOR,
                style.clone(),
            );
        }
    }
    cursor.y = bbox.max.y() + 1;
    Ok(())
}

fn render_inline_insert(
    term: &mut Terminal,
    cursor: &mut CursorState,
    _line_number: u32,
    column: usize,
    insertion: &str,
) -> std::io::Result<()> {
    render_ruler(
        term,
        None,
        Some(Color::Green),
        cursor,
        RulerKind::VerticalConnector,
    )?;
    let row = cursor.y - 1;
    let x = cursor.content_start as usize + column;
    let style = Style::default().with_fg(Some(Color::Green)).with_bold(true);
    term.put_str(x, row, &format!("╰─+{insertion}"), layer::MESSAGE, style);
    Ok(())
}

/// The short confidence/applicability tag shown on a fix (`Recommended`, …).
fn fix_tag(fix: &Fix) -> &'static str {
    match fix.applicability {
        Applicability::HasPlaceholders => "Template",
        Applicability::MaybeIncorrect if fix.confidence == Confidence::VeryHigh => "Suggested",
        _ => fix.confidence.as_str(),
    }
}

/// Pack several compact `old → new` fixes into a single `Fix` box with aligned
/// description / transform / confidence columns, so the `Fix` label isn't
/// repeated per row. `rows` is `(fix, old, new)`.
fn render_fix_list_box(
    term: &mut Terminal,
    cursor: &mut CursorState,
    rows: &[(&Fix, String, String)],
    continues: bool,
) -> std::io::Result<()> {
    let style = Style::default().with_fg(Some(Color::Green));

    // Column widths (in display cells).
    let desc_of = |fix: &Fix| {
        fix.description
            .as_ref()
            .map(AnnotatedString::to_plain_string)
            .unwrap_or_default()
    };
    let transform_of = |old: &str, new: &str| {
        let shown_new = if new.is_empty() { "(removed)" } else { new };
        format!("{old} → {shown_new}")
    };
    let desc_w = rows
        .iter()
        .map(|(fix, _, _)| UnicodeWidthStr::width(desc_of(fix).as_str()))
        .max()
        .unwrap_or(0);
    let trans_w = rows
        .iter()
        .map(|(_, old, new)| UnicodeWidthStr::width(transform_of(old, new).as_str()))
        .max()
        .unwrap_or(0);

    // Build the box body as one styled, newline-separated AnnotatedString.
    let num_w = count_digits(rows.len()).max(1);
    let mut builder = AnnotatedString::builder();
    for (index, (fix, old, new)) in rows.iter().enumerate() {
        if index > 0 {
            builder = builder.text("\n");
        }
        builder = builder.styled(
            format!("{:>num_w$}. ", index + 1),
            style.clone().with_bold(true),
        );
        let desc = desc_of(fix);
        let desc_pad = desc_w - UnicodeWidthStr::width(desc.as_str());
        builder = builder
            .text(desc)
            .text(" ".repeat(desc_pad + 3))
            .styled(
                old.clone(),
                Style::default()
                    .with_fg(Some(Color::Red))
                    .with_strikethrough(true),
            )
            .text(" → ");
        builder = if new.is_empty() {
            builder.styled("(removed)", Style::default().with_dimmed(true))
        } else {
            builder.styled(
                new.clone(),
                Style::default().with_fg(Some(Color::Green)).with_bold(true),
            )
        };
        let trans_used = UnicodeWidthStr::width(transform_of(old, new).as_str());
        builder = builder
            .text(" ".repeat(trans_w - trans_used + 3))
            .styled(fix_tag(fix), Style::default().with_dimmed(true));
    }

    // Connector elbow into the box, matching the orphan/note rows.
    let y = cursor.y;
    term.put(
        cursor.ruler_end as usize,
        y,
        if continues {
            box_charset::RIGHT_CONNECTOR
        } else {
            box_charset::BOTTOM_LEFT_CORNER
        },
        layer::CONNECTOR,
        style.clone(),
    );
    for x in cursor.ruler_end as usize + 1..cursor.content_start as usize {
        term.put(
            x,
            y,
            box_charset::HORIZONTAL,
            layer::CONNECTOR,
            style.clone(),
        );
    }

    let content = BBox::new(
        Point::new(cursor.content_start as usize, y),
        Point::new(cursor.content_end as usize, Point::MAX),
    );
    let bbox = term.render_text_with_box(
        Some("Fix".into()),
        &builder.build(),
        content,
        TextStyle::default(),
        layer::MESSAGE,
        PaddingValue::axes(1, 2),
        style.clone().with_bold(true),
        Style::default(),
        Some(style.clone()),
    );

    if continues {
        for row in y + 1..=bbox.max.y() + 1 {
            term.put(
                cursor.ruler_end as usize,
                row,
                box_charset::VERTICAL,
                layer::CONNECTOR,
                style.clone(),
            );
        }
    }
    cursor.y = bbox.max.y() + if continues { 2 } else { 1 };
    Ok(())
}

/// Render a small single-line replace/delete on one connector row: the fix
/// description, the `old → new` transform, and a confidence tag — no box, so
/// the change and its explanation read as a single unit.
fn render_inline_transform(
    term: &mut Terminal,
    cursor: &mut CursorState,
    fix: &Fix,
    old: &str,
    new: &str,
    continues: bool,
) -> std::io::Result<()> {
    let y = cursor.y;
    let green = Style::default().with_fg(Some(Color::Green));
    term.put(
        cursor.ruler_end as usize,
        y,
        if continues {
            box_charset::RIGHT_CONNECTOR
        } else {
            box_charset::BOTTOM_LEFT_CORNER
        },
        layer::CONNECTOR,
        green.clone(),
    );
    for x in cursor.ruler_end as usize + 1..cursor.content_start as usize {
        term.put(
            x,
            y,
            box_charset::HORIZONTAL,
            layer::CONNECTOR,
            green.clone(),
        );
    }

    // `Fix ·` label, description (plain), the transform, then the confidence tag. When they do
    // not fit on one row the transform and tag go on a second one, under the description.
    let description = fix
        .description
        .as_ref()
        .map(|d| d.to_plain_string())
        .filter(|d| !d.is_empty());
    let new_shown = if new.is_empty() { "(removed)" } else { new };
    let tag = format!("   [{}]", fix_tag(fix));
    let transform_width = UnicodeWidthStr::width(old)
        + 3
        + UnicodeWidthStr::width(new_shown)
        + UnicodeWidthStr::width(tag.as_str());
    let head_width = 6 + description
        .as_ref()
        .map_or(0, |d| UnicodeWidthStr::width(d.as_str()) + 3);
    let two_rows = description.is_some()
        && cursor.content_start as usize + head_width + transform_width
            > cursor.content_end as usize;

    let mut x = cursor.content_start as usize;
    x = term.put_str(x, y, "Fix", layer::MESSAGE, green.clone().with_bold(true));
    x = term.put_str(
        x,
        y,
        " · ",
        layer::MESSAGE,
        Style::default().with_dimmed(true),
    );
    let mut row = y;
    if let Some(description) = &description {
        x = term.put_str(x, y, description, layer::MESSAGE, green.clone());
        if two_rows {
            row = y + 1;
            x = cursor.content_start as usize + 2;
            if continues {
                term.put(
                    cursor.ruler_end as usize,
                    row,
                    box_charset::VERTICAL,
                    layer::CONNECTOR,
                    green.clone(),
                );
            }
        } else {
            x = term.put_str(x, y, "   ", layer::MESSAGE, Style::default());
        }
    }
    x = term.put_str(
        x,
        row,
        old,
        layer::MESSAGE,
        Style::default()
            .with_fg(Some(Color::Red))
            .with_strikethrough(true),
    );
    x = term.put_str(
        x,
        row,
        " → ",
        layer::MESSAGE,
        Style::default().with_dimmed(true),
    );
    x = if new.is_empty() {
        term.put_str(
            x,
            row,
            new_shown,
            layer::MESSAGE,
            green.clone().with_dimmed(true),
        )
    } else {
        term.put_str(x, row, new, layer::MESSAGE, green.clone().with_bold(true))
    };
    term.put_str(
        x,
        row,
        &tag,
        layer::MESSAGE,
        Style::default().with_dimmed(true),
    );
    cursor.y += row - y;

    cursor.y += 1;
    Ok(())
}

/// A single-line replace or delete small enough to show as `old → new`.
/// Returns `(old_text, new_text)` (new is empty for a delete).
fn preview_inline_replace(
    lines: &[Location],
    fix: &Fix,
    primary: Option<Span>,
) -> Option<(String, String)> {
    let [edit] = fix.source_edits() else {
        return None;
    };
    let (span, new) = match resolve_edit(edit.edit().clone(), primary)? {
        Edit::Replace { span, text, .. } => (span, text.to_string()),
        Edit::Delete { span, .. } => (span, String::new()),
        Edit::Insert { .. } => return None,
    };
    if new.contains(['\n', '\r']) {
        return None;
    }
    let line = lines.iter().find(|line| line.span().contains(&span))?;
    let source = location_text(line);
    let start = (span.start()).checked_sub(line.line_caret as usize)?;
    let end = (span.end()).checked_sub(line.line_caret as usize)?;
    if end > source.len() || !source.is_char_boundary(start) || !source.is_char_boundary(end) {
        return None;
    }
    let old = source[start..end].to_string();
    if old.contains(['\n', '\r']) || old.is_empty() {
        return None;
    }
    // Keep the transform compact; wide edits fall back to the block diff.
    if UnicodeWidthStr::width(old.as_str()) + UnicodeWidthStr::width(new.as_str()) > 32 {
        return None;
    }
    // Inline `old → new` omits the line number and surrounding context: if the edit targets a
    // different line than the primary label or `old` occurs more than once on its line, fall
    // back to the line-numbered diff block so the attachment site is unmistakable.
    if let Some(prim) = primary
        && !line.span().contains(&prim)
    {
        return None;
    }
    if source.matches(old.as_str()).count() > 1 {
        return None;
    }
    Some((old, new))
}

fn preview_inline_insert<'a>(
    lines: &'a [Location],
    fix: &Fix,
    primary: Option<Span>,
) -> Option<(&'a Location, usize, String)> {
    let [edit] = fix.source_edits() else {
        return None;
    };
    let Edit::Insert { at, text, .. } = resolve_edit(edit.edit().clone(), primary)? else {
        return None;
    };
    if text.is_empty()
        || text.as_str().contains(['\n', '\r'])
        || UnicodeWidthStr::width(text.as_str()) > 8
    {
        return None;
    }
    let line = lines
        .iter()
        .find(|line| line.span().contains(&Span::from_size(at as usize, 0)))?;
    // A bare `╰─+text` arrow only points unambiguously when the insertion sits directly under
    // a single primary source line; otherwise fall back to the line-numbered diff block.
    if lines.len() > 1
        || primary.is_some_and(|prim| !line.span().contains(&prim))
    {
        return None;
    }
    let source = location_text(line);
    let byte = (at as usize).checked_sub(line.line_caret as usize)?;
    if byte > source.len() || !source.is_char_boundary(byte) {
        return None;
    }
    Some((
        line,
        display::width(&source[..byte], 0, display::DEFAULT_TAB_WIDTH),
        text.to_string(),
    ))
}

fn render_diff_source(term: &mut Terminal, cursor: &mut CursorState, source: &str) {
    let style = Style::default()
        .with_fg(Some(Color::Cyan))
        .with_dimmed(true);
    term.put(
        cursor.ruler_end as usize,
        cursor.y,
        box_charset::RIGHT_CONNECTOR,
        layer::CONNECTOR,
        style.clone(),
    );
    for x in cursor.ruler_end as usize + 1..cursor.content_start as usize {
        term.put(
            x,
            cursor.y,
            box_charset::HORIZONTAL,
            layer::CONNECTOR,
            style.clone(),
        );
    }
    term.put_str(
        cursor.content_start as usize,
        cursor.y,
        &format!("→ {source}"),
        layer::MESSAGE,
        style,
    );
    cursor.y += 1;
}

/// Byte length of the longest common prefix of `a` and `b` (char-aligned).
fn common_prefix_bytes(a: &str, b: &str) -> usize {
    let mut n = 0;
    for (ca, cb) in a.char_indices().zip(b.char_indices()) {
        if ca.1 != cb.1 {
            break;
        }
        n = ca.0 + ca.1.len_utf8();
    }
    n
}

/// Extract the display-column window `[start_col, start_col + width)` from
/// `text`, adding `…` on any cut side. Grapheme- and width-aware.
pub(crate) fn window_line(text: &str, start_col: usize, width: usize) -> String {
    if start_col == 0 && UnicodeWidthStr::width(text) <= width {
        return text.to_string();
    }
    let cut_left = start_col > 0;
    let mut out = String::new();
    if cut_left {
        out.push('…');
    }
    // Reserve one column for a possible right ellipsis.
    let budget = width
        .saturating_sub(cut_left as usize)
        .saturating_sub(1)
        .max(1);
    let mut col = 0usize;
    let mut used = 0usize;
    let mut cut_right = false;
    for grapheme in text.graphemes(true) {
        let w = UnicodeWidthStr::width(grapheme).max(1);
        if col + w <= start_col {
            col += w;
            continue;
        }
        if used + w > budget {
            cut_right = true;
            break;
        }
        out.push_str(grapheme);
        used += w;
        col += w;
    }
    if cut_right {
        out.push('…');
    }
    out
}

/// Window each wide before/after diff pair around the changed region so the
/// edit stays in view. `−`/`+` share one window (anchored on the common prefix)
/// to keep their columns aligned. Rows that fit, or blocks whose sides differ
/// in length, pass through untouched.
fn window_diff_rows(
    before: &[(u32, String)],
    after: &[(u32, String)],
    avail: usize,
) -> (Vec<(u32, String)>, Vec<(u32, String)>) {
    if before.len() != after.len() {
        return (before.to_vec(), after.to_vec());
    }
    const CONTEXT: usize = 8;
    let mut new_before = Vec::with_capacity(before.len());
    let mut new_after = Vec::with_capacity(after.len());
    for ((line_b, b), (line_a, a)) in before.iter().zip(after) {
        if UnicodeWidthStr::width(b.as_str()) <= avail
            && UnicodeWidthStr::width(a.as_str()) <= avail
        {
            new_before.push((*line_b, b.clone()));
            new_after.push((*line_a, a.clone()));
            continue;
        }
        let prefix = common_prefix_bytes(b, a);
        let roi_col = UnicodeWidthStr::width(&b[..prefix]);
        let start_col = roi_col.saturating_sub(CONTEXT);
        new_before.push((*line_b, window_line(b, start_col, avail)));
        new_after.push((*line_a, window_line(a, start_col, avail)));
    }
    (new_before, new_after)
}

fn render_diff_row(
    term: &mut Terminal,
    cursor: &mut CursorState,
    line_number: u32,
    sign: char,
    text: &str,
    added: bool,
) {
    let row = cursor.y;
    let compact = term.diff_style() == DiffStyle::Compact;
    let truecolor = term.truecolor();
    let light = term.light_theme();

    // A tinted background (dark tint on dark terminals, pale tint on light ones)
    // with neutral code text so the code stays readable; the accent colours only
    // the sign/line-number/bar.
    let bg = match (light, added, truecolor) {
        (false, true, true) => Color::Rgb(22, 49, 34),
        (false, false, true) => Color::Rgb(58, 26, 30),
        (false, true, false) => Color::Ansi256(22),
        (false, false, false) => Color::Ansi256(52),
        (true, true, true) => Color::Rgb(198, 239, 206),
        (true, false, true) => Color::Rgb(255, 214, 214),
        (true, true, false) => Color::Ansi256(194),
        (true, false, false) => Color::Ansi256(224),
    };
    let code_fg = match (light, truecolor) {
        (false, true) => Some(Color::Rgb(210, 210, 210)),
        (true, true) => Some(Color::Rgb(38, 38, 38)),
        _ => None, // default terminal fg (light-on-dark or dark-on-light)
    };
    let accent = match (light, truecolor, added) {
        (true, true, true) => Color::Rgb(20, 110, 40),
        (true, true, false) => Color::Rgb(170, 30, 30),
        (_, _, true) => Color::Green,
        (_, _, false) => Color::Red,
    };

    // Code text + row fill.
    let row_style = if compact {
        Style::default().with_fg(Some(accent))
    } else {
        Style::default().with_bg(Some(bg)).with_fg(code_fg)
    };
    // Sign, line number, and the `┃` bar.
    let accent_style = if compact {
        Style::default().with_fg(Some(accent)).with_bold(true)
    } else {
        Style::default()
            .with_bg(Some(bg))
            .with_fg(Some(accent))
            .with_bold(true)
    };

    let row_end =
        (cursor.content_start as usize + 1 + UnicodeWidthStr::width(text) + 1).min(term.cols());
    if !compact {
        term.fill_range(
            cursor.ruler_start as usize,
            row_end,
            row,
            ' ',
            layer::MESSAGE,
            row_style.clone(),
        );
    }
    term.put_str(
        cursor.ruler_start as usize,
        row,
        &format!(
            "{:>width$}",
            line_number,
            width = cursor.number_width as usize
        ),
        layer::MESSAGE,
        accent_style.clone(),
    );
    term.put(
        cursor.ruler_end as usize,
        row,
        '┃',
        layer::MESSAGE,
        accent_style.clone(),
    );
    term.put(
        cursor.ruler_end as usize + 1,
        row,
        sign,
        layer::MESSAGE,
        accent_style,
    );
    term.put_str(
        cursor.content_start as usize + 1,
        row,
        text,
        layer::MESSAGE,
        row_style,
    );
    cursor.y += 1;
}

/// The resolved body layout for one diagnostic (see `docs/adaptive-layout.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyLayout {
    /// Classic inline markers + routed connector boxes.
    Inline,
    /// Numbered badges over the code + an aligned legend below.
    Figure,
    /// Numbered steps with the message at the end of each source line, read
    /// top-to-bottom. Used for declared sequences.
    Timeline,
    /// Each label alone on its source line: the message sits right after its underline, on
    /// the row below the code. No boxes, no connectors. Falls back to `Figure` when a
    /// message would not fit beside its underline.
    Tagged,
}

/// Decide the body layout for a diagnostic. `Adaptive` escalates to `Figure`
/// only when a single source line carries two or more spanned, message-bearing
/// secondary labels — the case where inline connectors start to cross.
fn resolve_body_layout(cfg: Layout, labels: &[Label], lines: &[Location]) -> BodyLayout {
    match cfg {
        Layout::Classic => BodyLayout::Inline,
        Layout::Figure => BodyLayout::Figure,
        Layout::Adaptive => {
            // A declared sequence renders as the numbered timeline.
            if labels
                .iter()
                .any(|label| label.relation() == LabelRelation::SequenceStep)
            {
                return BodyLayout::Timeline;
            }
            let mut per_line: HashMap<(ImmutableStr, u32), usize> = HashMap::new();
            for label in labels {
                if label.is_primary() || label.message().is_empty() {
                    continue;
                }
                let Some(span) = label.span() else { continue };
                let line = lines.iter().find(|line| {
                    label
                        .source()
                        .is_none_or(|source| source == line.filename.as_str())
                        && line.span().start() <= span.start()
                        && span.start() <= line.span().end()
                });
                if let Some(line) = line {
                    *per_line
                        .entry((line.filename.clone(), line.line))
                        .or_default() += 1;
                }
            }
            if per_line.values().any(|&count| count >= 2) {
                return BodyLayout::Figure;
            }
            // Two or more messages, every label alone on its line (the primary counts):
            // each message reads best right beside its own underline.
            let mut per_line_all: HashMap<(ImmutableStr, u32), usize> = HashMap::new();
            // a primary place and the message written for it are one place, not two
            let mut seen: Vec<(Option<&str>, usize, usize)> = Vec::new();
            let mut messages = 0usize;
            for label in labels {
                let Some(span) = label.span() else { continue };
                if !label.is_primary() && !label.message().is_empty() {
                    messages += 1;
                }
                let place = (label.source(), span.start(), span.end());
                if seen.contains(&place) {
                    continue;
                }
                seen.push(place);
                let line = lines.iter().find(|line| {
                    label
                        .source()
                        .is_none_or(|source| source == line.filename.as_str())
                        && line.span().start() <= span.start()
                        && span.start() <= line.span().end()
                });
                if let Some(line) = line {
                    *per_line_all
                        .entry((line.filename.clone(), line.line))
                        .or_default() += 1;
                }
            }
            if messages >= 2 && per_line_all.values().all(|&count| count == 1) {
                BodyLayout::Tagged
            } else {
                BodyLayout::Inline
            }
        }
    }
}

fn render_content(
    term: &mut Terminal,
    lines: SmallVec<[ComputedLocation; 1]>,
    strings: SmallVec<[AnnotatedString; 1]>,
    body: BodyLayout,
    bracket: Option<(u32, u32, Level)>,
    cursor: &mut CursorState,
) -> std::io::Result<()> {
    if lines.is_empty() {
        return Ok(());
    }

    // Messages beside their underlines need room: the widest line plus the longest message.
    // If that cannot be promised, show the labels as a figure instead.
    let mut body = body;
    if body == BodyLayout::Tagged {
        let tab = term.tab_width();
        let room = cursor.content_end as usize;
        let mut fits = true;
        'lines: for line in &lines {
            // walk the line as render_tokens lays it out: where each marked token ends
            let mut byte_end = line.line_caret as usize;
            let mut display_end = 0usize;
            for tok in &line.tokens {
                let byte_start = tok.caret as usize;
                let col = display_end + byte_start.saturating_sub(byte_end);
                if tok.kind != TokenKind::Inserted {
                    byte_end = byte_start + tok.text.len();
                }
                display_end = col + tok.token_width(col, tab);
                for marker in &tok.markers {
                    let Some(idx) = marker.message_idx() else {
                        continue;
                    };
                    let text = strings[idx].to_plain_string();
                    let width = UnicodeWidthStr::width(text.as_str());
                    if text.contains('\n')
                        || cursor.content_start as usize + display_end + 2 + width > room
                    {
                        fits = false;
                        break 'lines;
                    }
                }
            }
        }
        if !fits {
            body = BodyLayout::Figure;
        }
    }

    cursor.airy = body == BodyLayout::Tagged;
    let mut last_line_number = lines[0].line;
    let mut active_filename = lines[0].filename.clone();
    let mut positions: HashMap<Marker, Vec<(Point, usize)>> = HashMap::new();
    let mut source_rows = Vec::new();
    // Screen rows of the first/last multi-line-primary source line, filled in
    // during the loop and used to draw the gutter bracket afterwards.
    let mut bracket_min: Option<usize> = None;
    let mut bracket_max: Option<usize> = None;

    // Timeline aligns every step's end-of-line tag to one column, past the
    // widest source line.
    let tag_col = if body == BodyLayout::Timeline {
        let tab = term.tab_width();
        let max_width = lines
            .iter()
            .map(|line| computed_line_width(line, tab))
            .max()
            .unwrap_or(0);
        cursor.content_start as usize + max_width + 3
    } else {
        0
    };

    const MIN_GAP_FOR_ELLIPSIS: u32 = 3;

    for mut line in lines.into_iter() {
        let current_line_number = line.line;
        if line.filename != active_filename {
            render_ruler(term, None, None, cursor, RulerKind::VerticalConnector)?;
            render_filename(term, cursor, line.filename.as_str(), current_line_number, 1)?;
            active_filename = line.filename.clone();
            last_line_number = current_line_number;
        }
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

        // Row where this source line's code lands (render_tokens draws at
        // cursor.y after emitting its ruler).
        let code_row = cursor.y;
        source_rows.push(code_row);
        if let Some((first, last, _)) = bracket {
            if current_line_number == first {
                bracket_min = Some(code_row);
            }
            if current_line_number == last {
                bracket_max = Some(code_row);
            }
        }

        let tokens = std::mem::take(&mut line.tokens);
        term.render_tokens(&mut positions, line.line, line.line_caret, tokens, cursor)?;
    }

    cursor.airy = false;

    // Draw the multi-line primary bracket (╭ │ ╰) in the gutter column.
    if let (Some(min_y), Some(max_y)) = (bracket_min, bracket_max) {
        let level = bracket.map(|(_, _, level)| level).unwrap_or(Level::Error);
        let style = MessageType::from(level).style();
        let col = cursor.ruler_end as usize;
        term.put(
            col,
            min_y,
            box_charset::TOP_LEFT_CORNER,
            layer::MARKER,
            style.clone(),
        );
        for y in min_y + 1..max_y {
            term.put(col, y, box_charset::VERTICAL, layer::MARKER, style.clone());
        }
        term.put(
            col,
            max_y,
            box_charset::BOTTOM_LEFT_CORNER,
            layer::MARKER,
            style.clone(),
        );
    }

    // Figure and Timeline use the per-marker positions directly (each marker's
    // own span), not the point-keyed inversion the inline connectors need.
    if body == BodyLayout::Figure {
        return render_figure(term, cursor, positions, strings, &source_rows);
    }
    if body == BodyLayout::Tagged {
        return render_tagged(term, cursor, positions, strings, &source_rows);
    }
    if body == BodyLayout::Timeline {
        return render_timeline(term, cursor, positions, strings, tag_col);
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

/// Figure body: draw underlines + numbered badges over the code, then an
/// aligned legend below. No connector routing, so it never produces crossing
/// leader lines — the win over inline for dense multi-label diagnostics.
fn render_figure(
    term: &mut Terminal,
    cursor: &mut CursorState,
    positions: HashMap<Marker, Vec<(Point, usize)>>,
    strings: SmallVec<[AnnotatedString; 1]>,
    source_rows: &[usize],
) -> std::io::Result<()> {
    // Collapse each marker's per-token points into one span: leftmost column,
    // row, and total display width.
    struct MarkerSpan {
        x: usize,
        y: usize,
        width: usize,
        marker: Marker,
    }
    let mut spans: Vec<MarkerSpan> = positions
        .into_iter()
        .filter_map(|(marker, pts)| {
            let y = pts.iter().map(|(p, _)| p.y()).min()?;
            let x = pts.iter().map(|(p, _)| p.x()).min().unwrap();
            let end = pts
                .iter()
                .map(|(p, width)| p.x() + (*width).max(1))
                .max()
                .unwrap();
            Some(MarkerSpan {
                x,
                y,
                width: end.saturating_sub(x).max(1),
                marker,
            })
        })
        .collect();

    // Number message-bearing secondaries in reading order (top-to-bottom,
    // left-to-right). Legend lists them in that order below.
    spans.sort_by_key(|s| (s.y, s.x));
    let mut number_of: HashMap<u16, usize> = HashMap::new();
    let mut legend: Vec<(usize, Level, usize)> = Vec::new();
    for span in &spans {
        if let Some(message_idx) = span.marker.message_idx() {
            let n = legend.len() + 1;
            number_of.insert(span.marker.uid(), n);
            legend.push((n, span.marker.level(), message_idx));
        }
    }

    // Draw underlines into the padding rows `render_tokens` already reserved
    // (row below the code). Primaries first so secondaries overwrite their
    // sub-regions; badges (the number) sit one row below their span start.
    let mut draw_order: Vec<&MarkerSpan> = spans.iter().collect();
    draw_order.sort_by_key(|s| matches!(s.marker, Marker::Secondary { .. }));
    // Narrow (1-2 col) numbered badges are collected, then placed with a
    // collision check so adjacent digits don't read as one number.
    let mut narrow_badges: Vec<(
        usize, /*x*/
        usize, /*row*/
        usize, /*num*/
        Style,
    )> = Vec::new();
    for span in draw_order {
        let uy = span.y + 1;
        let style = MessageType::from(span.marker.level()).style();
        let number = number_of.get(&span.marker.uid()).copied();

        // Numbered span wide enough for a bracket badge: `└── 1 ──┘`. A
        // role-tagged span (expected/found) keeps its glyph instead.
        if let Some(num) = number
            && span.width >= 3
            && span.marker.role() == LabelRole::Normal
        {
            let bold = style.clone().with_bold(true);
            term.put(
                span.x,
                uy,
                box_charset::BOTTOM_LEFT_CORNER,
                layer::MARKER,
                bold.clone(),
            );
            for i in 1..span.width - 1 {
                term.put(
                    span.x + i,
                    uy,
                    box_charset::HORIZONTAL,
                    layer::MARKER,
                    bold.clone(),
                );
            }
            term.put(
                span.x + span.width - 1,
                uy,
                box_charset::BOTTOM_RIGHT_CORNER,
                layer::MARKER,
                bold.clone(),
            );
            let label = if span.width >= count_digits(num).max(1) + 4 {
                format!(" {num} ")
            } else {
                format!("{num}")
            };
            let label_w = UnicodeWidthStr::width(label.as_str());
            let start = span.x + span.width.saturating_sub(label_w) / 2;
            term.put_str(start, uy, &label, layer::MARKER, bold);
            continue;
        }

        // Otherwise: role/primary/secondary underline; a numbered narrow span's
        // digit is deferred to the collision-aware pass below.
        let glyph = span.marker.underline_glyph();
        for i in 0..span.width {
            term.put(span.x + i, uy, glyph, layer::MARKER, style.clone());
        }
        if let Some(num) = number {
            narrow_badges.push((span.x, uy + 1, num, style.with_bold(true)));
        }
    }

    // Place narrow badges row by row: inline digits when they're far enough
    // apart, else a right-ladder (`╰ n`) so the numbers never merge.
    narrow_badges.sort_by_key(|(x, row, _, _)| (*row, *x));
    let mut i = 0;
    while i < narrow_badges.len() {
        let row = narrow_badges[i].1;
        let group_end = narrow_badges[i..]
            .iter()
            .position(|(_, r, _, _)| *r != row)
            .map_or(narrow_badges.len(), |offset| i + offset);
        let group = &narrow_badges[i..group_end];
        let collides = group.windows(2).any(|pair| {
            let digits = count_digits(pair[0].2).max(1);
            pair[1].0 < pair[0].0 + digits + 1
        });
        let ladder_end = row + group.len();
        let ladder_crosses_source = source_rows
            .iter()
            .any(|&source_row| row <= source_row && source_row <= ladder_end);
        if collides && !ladder_crosses_source {
            // Leftmost badge descends deepest; each `│` rides down to its elbow.
            let n = group.len();
            // Extend the gutter down the ladder's extra rows.
            let gutter = Style::default().with_dimmed(true);
            for r in row..=row + n {
                term.put(
                    cursor.ruler_end as usize,
                    r,
                    box_charset::VERTICAL,
                    layer::CONNECTOR,
                    gutter.clone(),
                );
            }
            for (index, &(x, _, num, ref badge_style)) in group.iter().enumerate() {
                let elbow_row = row + (n - index);
                for r in row..elbow_row {
                    term.put(
                        x,
                        r,
                        box_charset::VERTICAL,
                        layer::MARKER,
                        badge_style.clone(),
                    );
                }
                term.put(
                    x,
                    elbow_row,
                    box_charset::BOTTOM_LEFT_CORNER,
                    layer::MARKER,
                    badge_style.clone(),
                );
                term.put_str(
                    x + 1,
                    elbow_row,
                    &format!(" {num}"),
                    layer::MARKER,
                    badge_style.clone(),
                );
                cursor.y = cursor.y.max(elbow_row + 1);
            }
        } else if collides {
            // Source lines are already laid out. A vertical ladder here would
            // overwrite a later-rendered code row (commonly an earlier source
            // location shown after the primary). Keep all badges on this free
            // marker row and separate them horizontally instead.
            let mut next_free = 0usize;
            for &(x, r, num, ref badge_style) in group {
                let placed = x.max(next_free);
                term.put_str(
                    placed,
                    r,
                    &format!("{num}"),
                    layer::MARKER,
                    badge_style.clone(),
                );
                next_free = placed + count_digits(num).max(1) + 1;
            }
        } else {
            for &(x, r, num, ref badge_style) in group {
                term.put_str(x, r, &format!("{num}"), layer::MARKER, badge_style.clone());
            }
        }
        i = group_end;
    }

    if legend.is_empty() {
        return Ok(());
    }

    // Spacer row between code and legend.
    render_ruler(term, None, None, cursor, RulerKind::VerticalConnector)?;

    let count = legend.len();
    let badge_col = cursor.content_start as usize;
    let number_width = count_digits(count).max(1);
    for (idx, (num, level, message_idx)) in legend.into_iter().enumerate() {
        let y = cursor.y;
        let style = Style::default().with_fg(Some(level.color()));
        let continues = idx + 1 < count;

        // Connector elbow on the ruler column, matching orphan/note rows.
        term.put(
            cursor.ruler_end as usize,
            y,
            if continues || cursor.more_below {
                box_charset::RIGHT_CONNECTOR
            } else {
                box_charset::BOTTOM_LEFT_CORNER
            },
            layer::CONNECTOR,
            style.clone(),
        );
        for x in cursor.ruler_end as usize + 1..badge_col {
            term.put(
                x,
                y,
                box_charset::HORIZONTAL,
                layer::CONNECTOR,
                style.clone(),
            );
        }

        // Right-aligned number badge, then the message text after a gap.
        term.put_str(
            badge_col,
            y,
            &format!("{num:>width$}", width = number_width),
            layer::MESSAGE,
            style.clone().with_bold(true),
        );
        let text_x = badge_col + number_width + 2;
        let bbox = term.render_text(
            &strings[message_idx],
            BBox::new(
                Point::new(text_x, y),
                Point::new(cursor.content_end as usize, Point::MAX),
            ),
            TextStyle::default(),
            layer::MESSAGE,
            style.clone(),
        );

        if continues {
            for row in y + 1..=bbox.max.y() + 1 {
                term.put(
                    cursor.ruler_end as usize,
                    row,
                    box_charset::VERTICAL,
                    layer::CONNECTOR,
                    style.clone(),
                );
            }
        }
        cursor.y = bbox.max.y() + if continues { 2 } else { 1 };
    }

    Ok(())
}

/// Tagged body: underline every label on the row below its code and write the message of
/// each secondary right after its underline. Degrades to the figure (legend below) when a
/// message is several lines or would run past the terminal.
fn render_tagged(
    term: &mut Terminal,
    cursor: &mut CursorState,
    positions: HashMap<Marker, Vec<(Point, usize)>>,
    strings: SmallVec<[AnnotatedString; 1]>,
    source_rows: &[usize],
) -> std::io::Result<()> {
    struct Tag {
        x: usize,
        y: usize,
        width: usize,
        marker: Marker,
    }
    let tags: Vec<Tag> = positions
        .iter()
        .filter_map(|(marker, pts)| {
            let y = pts.iter().map(|(p, _)| p.y()).min()?;
            let x = pts.iter().map(|(p, _)| p.x()).min()?;
            let end = pts.iter().map(|(p, w)| p.x() + (*w).max(1)).max()?;
            Some(Tag {
                x,
                y,
                width: end.saturating_sub(x).max(1),
                marker: *marker,
            })
        })
        .collect();

    // a message beside its underline needs one line and the room for it
    let fits = tags.iter().all(|tag| {
        let Some(idx) = tag.marker.message_idx() else {
            return true;
        };
        let text = strings[idx].to_plain_string();
        !text.contains('\n')
            && tag.x + tag.width + 2 + UnicodeWidthStr::width(text.as_str())
                <= cursor.content_end as usize
    });
    if !fits {
        return render_figure(term, cursor, positions, strings, source_rows);
    }

    // a place made of several tokens has a marker on each run: its message goes after the whole run
    let message_x = |tag: &Tag| {
        let mut end = tag.x + tag.width;
        loop {
            let more = tags.iter().find(|t| t.y == tag.y && t.x <= end && t.x + t.width > end);
            match more {
                Some(t) => end = t.x + t.width,
                None => return end,
            }
        }
    };
    for tag in &tags {
        let row = tag.y + 1;
        let style = MessageType::from(tag.marker.level()).style();
        let glyph = tag.marker.underline_glyph();
        for i in 0..tag.width {
            term.put(tag.x + i, row, glyph, layer::MARKER, style.clone());
        }
        if let Some(idx) = tag.marker.message_idx() {
            term.render_text(
                &strings[idx],
                BBox::new(
                    Point::new(message_x(tag) + 1, row),
                    Point::new(cursor.content_end as usize, row + 1),
                ),
                TextStyle::default(),
                layer::MESSAGE,
                style,
            );
        }
    }
    Ok(())
}

/// Total display width of a rendered source line (tab- and width-aware),
/// mirroring the column maths in `render_tokens`.
fn computed_line_width(line: &ComputedLocation, tab_width: usize) -> usize {
    let mut byte_end = line.line_caret as usize;
    let mut display_end = 0usize;
    for tok in &line.tokens {
        let byte_start = tok.caret as usize;
        let gap = byte_start.saturating_sub(byte_end);
        let col = display_end + gap;
        if tok.kind != TokenKind::Inserted {
            byte_end = byte_start + tok.text.len();
        }
        display_end = col + tok.token_width(col, tab_width);
    }
    display_end
}

/// Timeline body: number message-bearing markers in source order and place each
/// message at the end of its code line, aligned to `tag_col`. Degrades to the
/// figure when the tags wouldn't fit the terminal width.
fn render_timeline(
    term: &mut Terminal,
    cursor: &mut CursorState,
    positions: HashMap<Marker, Vec<(Point, usize)>>,
    strings: SmallVec<[AnnotatedString; 1]>,
    tag_col: usize,
) -> std::io::Result<()> {
    struct Step {
        y: usize,
        x: usize,
        width: usize,
        level: Level,
        message: usize,
    }
    let mut steps: Vec<Step> = positions
        .iter()
        .filter_map(|(marker, pts)| {
            let message = marker.message_idx()?;
            let y = pts.iter().map(|(p, _)| p.y()).min()?;
            let x = pts.iter().map(|(p, _)| p.x()).min().unwrap();
            let end = pts.iter().map(|(p, w)| p.x() + (*w).max(1)).max().unwrap();
            Some(Step {
                y,
                x,
                width: end.saturating_sub(x).max(1),
                level: marker.level(),
                message,
            })
        })
        .collect();
    steps.sort_by_key(|step| (step.y, step.x));

    let num_w = count_digits(steps.len()).max(1);
    let longest = steps
        .iter()
        .map(|step| UnicodeWidthStr::width(strings[step.message].to_plain_string().as_str()))
        .max()
        .unwrap_or(0);
    // Fall back to the figure (legend below) when end-of-line tags overflow.
    if steps.is_empty() || tag_col + num_w + 2 + longest > term.cols() {
        let source_rows: Vec<_> = steps.iter().map(|step| step.y).collect();
        return render_figure(term, cursor, positions, strings, &source_rows);
    }

    for (index, step) in steps.iter().enumerate() {
        let number = index + 1;
        let style = MessageType::from(step.level).style();
        for j in 0..step.width {
            term.put(step.x + j, step.y + 1, '~', layer::MARKER, style.clone());
        }
        term.put_str(
            tag_col,
            step.y,
            &format!("{number:>num_w$}  "),
            layer::MESSAGE,
            style.clone().with_bold(true),
        );
        term.render_text(
            &strings[step.message],
            BBox::new(
                Point::new(tag_col + num_w + 2, step.y),
                Point::new(cursor.content_end as usize, step.y + 1),
            ),
            TextStyle::default(),
            layer::MESSAGE,
            style,
        );
    }

    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MessageType {
    /// Informational note (e.g., "note: candidate function defined here")
    Note = 1,
    /// What a mismatch is measured against ("the function returns i64, declared here")
    Expected = 1 << 5,
    /// Helpful suggestion for improvement
    Help = 1 << 1,
    /// Warning that doesn't prevent compilation
    Warning = 1 << 2,
    /// What does not match ("%s is i32, defined here")
    Found = 1 << 6,
    /// Error that prevents successful compilation
    Error = 1 << 4,
    /// Fatal error that stops compilation immediately
    Fatal = 1 << 7,
}

impl MessageType {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Note => "Note",
            Self::Expected => "Expected",
            Self::Found => "Found",
            Self::Help => "Help",
            Self::Warning => "Warning",
            Self::Error => "Error",
            Self::Fatal => "Fatal Error",
        }
    }

    fn style(&self) -> Style {
        match self {
            Self::Note | Self::Expected => Style::default().with_fg(Some(Color::Cyan)),
            Self::Found => Style::default().with_fg(Some(Color::Red)),
            Self::Help => Style::default().with_fg(Some(Color::Green)),
            Self::Warning => Style::default().with_fg(Some(Color::Yellow)),
            Self::Error => Style::default().with_fg(Some(Color::Red)),
            Self::Fatal => Style::default().with_fg(Some(Color::Magenta)),
        }
    }

    fn z_offset(&self) -> u8 {
        match self {
            MessageType::Note | MessageType::Expected => 0,
            MessageType::Found => 4,
            MessageType::Help => 1,
            MessageType::Warning => 2,
            MessageType::Error => 4,
            MessageType::Fatal => 7,
        }
    }
}

impl From<usize> for MessageType {
    fn from(value: usize) -> Self {
        match value {
            1 => Self::Note,
            32 => Self::Expected,
            64 => Self::Found,
            2 => Self::Help,
            4 => Self::Warning,
            16 => Self::Error,
            128 => Self::Fatal,
            _ => Self::Fatal,
        }
    }
}

impl MessageType {
    const ALL: &'static [MessageType] = &[
        Self::Note,
        Self::Expected,
        Self::Help,
        Self::Warning,
        Self::Found,
        Self::Error,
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
            Level::Fatal | Level::Panic => Self::Fatal,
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
        // Primary spans underline with `^`, secondary with `~`, and a
        // role-tagged span with its own glyph (`═` expected / `╍` found), so
        // the error site — and a mismatch's two sides — read at a glance.
        let is_primary = ms.iter().any(|(m, _)| matches!(m, Marker::Primary { .. }));
        let role_glyph = ms
            .iter()
            .map(|(m, _)| m.underline_glyph())
            .find(|&g| g == '═' || g == '╍');
        let mut items: Vec<_> = ms
            .into_iter()
            .map(|(m, len)| match m {
                Marker::Primary { level, .. } => (MessageType::from(level), None, None, 0, len),
                Marker::Secondary {
                    message_idx,
                    level,
                    role,
                    ..
                } => {
                    let kind = match role {
                        LabelRole::Expected => MessageType::Expected,
                        LabelRole::Found => MessageType::Found,
                        _ => MessageType::from(level),
                    };
                    (kind, message_idx.clone(), None, 1, len)
                }
            })
            .collect();
        items.sort_by_key(|(_, _, _, z, _)| *z);
        let max_len = items
            .iter()
            .fold(1usize, |acc, (_, _, _, _, len)| acc.max(*len));

        let glyph = role_glyph.unwrap_or(if is_primary { '^' } else { '~' });
        let marker_chars = vec![glyph; max_len];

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
    if notes.is_empty() && help.is_empty() {
        return Ok(());
    }
    render_ruler(term, None, None, cursor, RulerKind::VerticalConnector)?;
    let mut orphans: Vec<_> = notes.into_iter().map(|n| (n, Level::Note)).collect();

    for h in help {
        orphans.push((h, Level::Help));
    }

    let orphans_len = orphans.len();
    for (idx, (orphan, level)) in orphans.into_iter().enumerate() {
        let color = level.color();
        let title = MessageType::from(level).as_str();
        let y = cursor.y;

        let continues = idx + 1 < orphans_len;
        let style = Style::default().with_fg(Some(color));
        let content = BBox::new(
            Point::new(cursor.content_start as usize, y),
            Point::new(cursor.content_end as usize, Point::MAX),
        );
        let bbox = term.render_text_with_box(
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

        // Attach at the box's mid-height with a `┤` T, matching the fix boxes.
        let branch_row = (bbox.min.y() + bbox.max.y()) / 2;
        for row in y..branch_row {
            term.put(
                cursor.ruler_end as usize,
                row,
                box_charset::VERTICAL,
                layer::CONNECTOR,
                style.clone(),
            );
        }
        term.put(
            cursor.ruler_end as usize,
            branch_row,
            if continues {
                box_charset::RIGHT_CONNECTOR
            } else {
                box_charset::BOTTOM_LEFT_CORNER
            },
            layer::CONNECTOR,
            style.clone(),
        );
        for x in cursor.ruler_end as usize + 1..bbox.min.x() {
            term.put(
                x,
                branch_row,
                box_charset::HORIZONTAL,
                layer::CONNECTOR,
                style.clone(),
            );
        }
        term.put(
            bbox.min.x(),
            branch_row,
            box_charset::LEFT_CONNECTOR,
            layer::MESSAGE,
            style.clone(),
        );
        if continues {
            // `cursor.y` advances to `bbox.max.y() + 2` for the next box. Paint
            // the intervening separator row as well so stacked Note/Help boxes
            // share one unbroken ruler spine.
            for row in branch_row + 1..=bbox.max.y() + 1 {
                term.put(
                    cursor.ruler_end as usize,
                    row,
                    box_charset::VERTICAL,
                    layer::CONNECTOR,
                    style.clone(),
                );
            }
        }
        cursor.y = bbox.max.y() + if continues { 2 } else { 1 };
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
        role: LabelRole,
    },
}

impl Marker {
    fn message_idx(&self) -> Option<usize> {
        match self {
            Marker::Primary { .. } => None,
            Marker::Secondary { message_idx, .. } => *message_idx,
        }
    }

    /// The underline glyph for this marker: role-specific (`═`/`╍`) if set,
    /// else `^` for primary / `~` for secondary.
    fn underline_glyph(&self) -> char {
        match self {
            Marker::Secondary {
                role: LabelRole::Expected,
                ..
            } => '═',
            Marker::Secondary {
                role: LabelRole::Found,
                ..
            } => '╍',
            Marker::Primary { .. } => '^',
            Marker::Secondary { .. } => '~',
        }
    }

    fn set_message_idx(&mut self, idx: Option<usize>) {
        match self {
            Marker::Primary { .. } => {}
            Marker::Secondary { message_idx, .. } => *message_idx = idx,
        }
    }

    fn uid(&self) -> u16 {
        match self {
            Marker::Primary { uid, .. } => *uid,
            Marker::Secondary { uid, .. } => *uid,
        }
    }

    fn level(&self) -> Level {
        match self {
            Marker::Primary { level, .. } | Marker::Secondary { level, .. } => *level,
        }
    }

    fn role(&self) -> LabelRole {
        match self {
            Marker::Primary { .. } => LabelRole::Normal,
            Marker::Secondary { role, .. } => *role,
        }
    }

    fn weight(&self) -> usize {
        match self {
            Marker::Primary { .. } => 9,
            Marker::Secondary { .. } => 8,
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
    fn token_width(&self, start_column: usize, tab_width: usize) -> usize {
        display::width(self.text.as_str(), start_column, tab_width)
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

    for line in lines {
        let line_span = line.span();
        let line_filename = line.filename.clone();
        // Get the primary marker so we use
        let primary_marker = labels
            .iter()
            .filter(|l| l.is_primary)
            .filter(|label| {
                label
                    .source
                    .as_ref()
                    .is_none_or(|source| source == &line_filename)
            })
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

        // Get all the markers in the give location
        let spans = labels
            .iter()
            .filter(|label| {
                label
                    .source
                    .as_ref()
                    .is_none_or(|source| source == &line_filename)
            })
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

        let line = split_marker_pass(line.into(), spans, primary_marker);
        let line = deduplicate_marker_messages(line);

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

        // Find split points that fall strictly inside this token, on a character boundary: a marker that starts or
        // ends inside a multi-byte character covers the whole character
        let mut splits: Vec<usize> = split_points
            .iter()
            .filter(|&&p| {
                p > span.start()
                    && p < span.end()
                    && tok.text.as_str().is_char_boundary(p - span.start())
            })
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
                        role: l.role,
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

fn deduplicate_marker_messages(mut line: ComputedLocation) -> ComputedLocation {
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
        let mut byte_end = line_caret as usize;
        let mut display_end = 0usize;
        let mut token_widths = Vec::with_capacity(tokens.len());
        let token_columns: Vec<usize> = tokens
            .iter()
            .map(|tok| {
                let byte_start = tok.caret as usize;
                let gap = byte_start.saturating_sub(byte_end);
                let col = display_end + gap;
                if tok.kind != TokenKind::Inserted {
                    byte_end = byte_start + tok.text.len();
                }
                let width = tok.token_width(col, self.tab_width());
                token_widths.push(width);
                display_end = col + width;
                col
            })
            .collect();

        // Find the content span
        let min_col = 0; // Always start from column 0 to preserve indentation

        let max_col = token_columns
            .iter()
            .zip(&token_widths)
            .map(|(&col, &width)| col + width)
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
                let (_, bottom_padding) =
                    self.render_token(tok, x, cursor.y - 1, tok_col, positions)?;
                max_bottom_padding = max_bottom_padding.max(bottom_padding);

                // Update current column to the end of this token
                current_col = tok_col + token_widths[i];
            }

            let new_y = cursor.y
                + if cursor.airy && max_bottom_padding > 0 {
                    max_bottom_padding.max(2)
                } else {
                    max_bottom_padding
                };
            render_ruler_range(self, None, None, cursor, cursor.y..new_y, RulerKind::Dotted)?;
            cursor.y = new_y;
        } else if !has_markers {
            // Case 2: Line overflows but no markers — show from start with ellipsis
            let render_start_x = cursor.x;
            let visible_end = available_width.saturating_sub(3);
            let mut current_col = 0;

            for (i, tok) in tokens.iter().enumerate() {
                let tok_col = token_columns[i];
                let tok_end = tok_col + token_widths[i];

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
                let (_, bottom_padding) =
                    self.render_token(tok, x, cursor.y - 1, tok_col, positions)?;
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

            let new_y = cursor.y
                + if cursor.airy && max_bottom_padding > 0 {
                    max_bottom_padding.max(2)
                } else {
                    max_bottom_padding
                };
            render_ruler_range(self, None, None, cursor, cursor.y..new_y, RulerKind::Dotted)?;
            cursor.y = new_y;
        } else {
            // Case 3: Line overflows WITH markers

            // Find marker column range
            let marker_cols: Vec<usize> = tokens
                .iter()
                .enumerate()
                .filter(|(_, tok)| !tok.markers.is_empty())
                .flat_map(|(i, _tok)| {
                    let start = token_columns[i];
                    let end = start + token_widths[i];
                    vec![start, end]
                })
                .collect();

            if marker_cols.is_empty() {
                let new_y = cursor.y
                    + if cursor.airy && max_bottom_padding > 0 {
                        max_bottom_padding.max(2)
                    } else {
                        max_bottom_padding
                    };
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
                let tok_end = tok_col + token_widths[i];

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
                    if clip_amount >= token_widths[i] {
                        continue;
                    }

                    let (visible_text, visible_width) = display::window(
                        tok.text.as_str(),
                        clip_amount,
                        visible_end.saturating_sub(visible_start),
                        self.tab_width(),
                    );
                    let marker_point = Point::new(x, cursor.y - 1);
                    let style = self.token_style(tok);
                    self.put_str_at_column(
                        x,
                        cursor.y - 1,
                        &visible_text,
                        layer::SYNTAX,
                        style,
                        visible_start,
                    );

                    for marker in &tok.markers {
                        positions
                            .entry(*marker)
                            .or_insert(vec![])
                            .push((marker_point, visible_width));
                        if marker.message_idx().is_some() {
                            max_bottom_padding = max_bottom_padding.max(2);
                        } else {
                            max_bottom_padding = max_bottom_padding.max(1);
                        }
                    }
                    current_col = visible_start + visible_width;
                } else if tok_end > visible_end {
                    // Token extends beyond visible range
                    let max_width = visible_end.saturating_sub(tok_col);
                    let (visible_text, visible_width) =
                        display::window(tok.text.as_str(), 0, max_width, self.tab_width());
                    let marker_point = Point::new(x, cursor.y - 1);
                    let style = self.token_style(tok);
                    self.put_str_at_column(
                        x,
                        cursor.y - 1,
                        &visible_text,
                        layer::SYNTAX,
                        style,
                        tok_col,
                    );

                    for marker in &tok.markers {
                        positions
                            .entry(*marker)
                            .or_insert(vec![])
                            .push((marker_point, visible_width));
                        if marker.message_idx().is_some() {
                            max_bottom_padding = max_bottom_padding.max(2);
                        } else {
                            max_bottom_padding = max_bottom_padding.max(1);
                        }
                    }
                    current_col = tok_col + visible_width;
                } else {
                    // Token fully visible
                    let (_, bottom_padding) =
                        self.render_token(tok, x, cursor.y - 1, tok_col, positions)?;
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

            let new_y = cursor.y
                + if cursor.airy && max_bottom_padding > 0 {
                    max_bottom_padding.max(2)
                } else {
                    max_bottom_padding
                };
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
        source_column: usize,
        positions: &mut HashMap<Marker, Vec<(Point, usize)>>,
    ) -> std::io::Result<(usize, usize)> {
        let mut current_x = x;
        let mut padding_bottom = 0usize;

        let style = self.token_style(tok);
        let marker_point = Point::new(current_x, y);
        current_x = self.put_str_at_column(
            current_x,
            y,
            tok.text.as_str(),
            layer::SYNTAX,
            style,
            source_column,
        );

        // Track position for each marker on this token
        for marker in &tok.markers {
            positions.entry(*marker).or_insert(vec![]).push((
                marker_point,
                display::width(tok.text.as_str(), source_column, self.tab_width()),
            ));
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

            let tmp_width = self.max_message_width() - if is_single_message { 0 } else { 2 };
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

        // A single annotation box should use the message's natural outer
        // width. Measuring only the content and then using that value as the
        // *outer* box width subtracts padding twice and causes eager wrapping.
        if is_single_message {
            let (id, bitmask, confidence) = new_list[0];
            let level = MessageType::from(bitmask);
            let mut message = AnnotatedString::builder();
            if let Some(confidence) = confidence {
                message = message.styled(format!("{}: ", confidence.as_str()), confidence.style());
            }
            let message = message.extend(strings[id].clone()).build();
            let content_limit = self
                .max_message_width()
                .saturating_sub(padding.horizontal());
            let (content_width, content_height) =
                Self::measure_text(&message, content_limit, TextStyle::default());
            max_width = (content_width + padding.horizontal())
                .max(level.as_str().len() + 4)
                .min(container.width());
            max_height = content_height + padding.vertical();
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
                    cursor.x + self.max_message_width() - padding.horizontal(),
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

        // The junction sits ON the box border, so it must draw at the box's
        // layer (MESSAGE) — at CONNECTOR the border would paint over it.
        match from_side {
            Direction::Up => self.put(
                message_position.x(),
                message.min.y(),
                box_charset::TOP_CONNECTOR,
                layer::MESSAGE,
                style.clone(),
            ),
            Direction::Down => self.put(
                message_position.x(),
                message.max.y(),
                box_charset::BOTTOM_CONNECTOR,
                layer::MESSAGE,
                style.clone(),
            ),
            Direction::Left => self.put(
                message.min.x(),
                message_position.y(),
                box_charset::LEFT_CONNECTOR,
                layer::MESSAGE,
                style.clone(),
            ),
            Direction::Right => self.put(
                message.max.x(),
                message_position.y(),
                box_charset::RIGHT_CONNECTOR,
                layer::MESSAGE,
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
    use super::{CursorState, render_diagnostic, render_diff_row, window_diff_rows, window_line};
    use crate::basic::{
        Confidence, Diagnostic, Edit, Fix, Label, LabelGroupId, LabelRelation, Level,
    };
    use crate::location::{Location, TokenKind};
    use crate::renderer::fix_preview::{preview_fix, preview_fix_block};
    use crate::renderer::terminal::Terminal;
    use crate::span::Span;

    /// Render a Diagnostic to plain text (no color).
    fn render_to_string(d: Diagnostic) -> String {
        render_to_string_width(d, 80)
    }

    fn render_to_string_width(d: Diagnostic, width: u16) -> String {
        let mut term = Terminal::with_width(width);
        render_diagnostic(&mut term, d).unwrap();
        let mut buf = termcolor::Buffer::no_color();
        term.flush(&mut buf).unwrap();
        String::from_utf8(buf.into_inner()).unwrap()
    }

    /// Render forcing full block diffs (`DiffStyle::Full`), so tests that assert
    /// the `┃−`/`┃+` block machinery aren't affected by the inline-transform
    /// shortcut that `Auto` now applies to small single-line edits.
    fn render_to_string_full(d: Diagnostic) -> String {
        use crate::config::{DiffStyle, RendererConfig};
        let mut term = Terminal::with_config(&RendererConfig {
            width: Some(80),
            diff_style: DiffStyle::Full,
            ..RendererConfig::default()
        });
        render_diagnostic(&mut term, d).unwrap();
        let mut buf = termcolor::Buffer::no_color();
        term.flush(&mut buf).unwrap();
        String::from_utf8(buf.into_inner()).unwrap()
    }

    /// A marker that starts or ends inside a multi-byte character covers the whole character instead of splitting it.
    #[test]
    fn a_marker_inside_a_multi_byte_character_covers_the_character() {
        // `a → b`: the arrow is bytes 2..5; the marker covers only its first byte
        let line = Location::builder("t.dl", 1, 0)
            .with_token("a \u{2192} b", 0, TokenKind::Plain)
            .build();
        let mut d = Diagnostic::default();
        d.lines.push(line);
        d.labels.push(Label::primary(Some(Span::from_size(2, 1)), "here", Level::Error));
        let out = render_to_string(d);
        assert!(out.contains("a \u{2192} b"), "{out}");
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
        d.labels.push(Label::primary(
            Some(Span::from_size(20, 4)),
            "redefinition",
            Level::Error,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(0, 5)),
            "first defined here",
            Level::Note,
        ));

        let out = render_to_string(d);
        let beta = out.find("beta").expect("primary line rendered");
        let alpha = out.find("alpha").expect("secondary line rendered");
        assert!(
            beta < alpha,
            "primary line (5/`beta`) must render before earlier secondary (1/`alpha`):\n{out}"
        );
    }

    /// Two message-bearing secondaries on one line would make inline connectors
    /// cross, so Adaptive escalates to the numbered figure: a legend, no boxes.
    #[test]
    fn adaptive_uses_figure_when_labels_would_cross() {
        let line = Location::builder("t.dl", 1, 0)
            .with_token("aa", 0, TokenKind::Plain)
            .with_token("bb", 3, TokenKind::Plain)
            .with_token("cc", 6, TokenKind::Plain)
            .build();
        let mut d = Diagnostic::default();
        d.lines.push(line);
        d.labels.push(Label::primary(
            Some(Span::from_size(0, 8)),
            "bad expr",
            Level::Error,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(3, 2)),
            "second thing",
            Level::Warning,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(6, 2)),
            "third thing",
            Level::Note,
        ));

        let out = render_to_string(d);
        assert!(
            !out.contains('╭'),
            "two same-line secondaries must render as a figure (no boxes):\n{out}"
        );
        assert!(
            out.contains("second thing") && out.contains("third thing"),
            "figure legend must list every secondary message:\n{out}"
        );
    }

    /// Every label alone on its own line: each message sits right beside its underline, no
    /// boxes, no legend, and a blank row after every marked line.
    #[test]
    fn labels_alone_on_their_lines_are_tagged_beside_their_underlines() {
        let first = "func.func @f() -> i64 {";
        let second = "  %s = op : i32";
        let third = "func.return %s : i32";
        let (second_at, third_at) = (100usize, 200usize);
        let mut d = Diagnostic::default();
        d.lines
            .push(Location::plain("t.dil", 3, third_at, third, third_at));
        d.lines.push(Location::plain("t.dil", 1, 0, first, 0));
        d.lines
            .push(Location::plain("t.dil", 2, second_at, second, second_at));
        d.labels.push(Label::primary(
            Some(Span::from_size(third_at, 11)),
            "bad return",
            Level::Error,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(18, 3)),
            "declared here",
            Level::Note,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(second_at + 2, 2)),
            "defined here",
            Level::Error,
        ));

        let out = render_to_string(d);
        assert!(
            !out.contains('╭') && !out.contains("├─1"),
            "tagged: no boxes, no legend:
{out}"
        );
        let row = |needle: &str| {
            out.lines()
                .position(|l| l.contains(needle))
                .unwrap_or_else(|| panic!("{needle} in:\n{out}"))
        };
        let lines: Vec<&str> = out.lines().collect();
        // the message is on the underline row, right under its code line
        assert_eq!(row("declared here"), row("func.func") + 1, "{out}");
        assert_eq!(row("defined here"), row("%s = op") + 1, "{out}");
        // and a blank gutter row follows each marked line
        assert!(
            lines[row("declared here") + 1]
                .trim_matches(|c: char| c == ' ' || c == '┆')
                .is_empty(),
            "{out}"
        );
        assert!(
            lines[row("^^^") + 1]
                .trim_matches(|c: char| c == ' ' || c == '┆')
                .is_empty(),
            "{out}"
        );
    }

    /// An expected/found label in a box is titled by what it is, not by its level.
    #[test]
    fn role_labels_in_boxes_are_titled_expected_and_found() {
        let line = Location::plain("t.dl", 1, 0, "let x: i64 = y;", 0);
        let mut d = Diagnostic::default();
        d.lines.push(line);
        d.labels.push(Label::primary(
            Some(Span::from_size(13, 1)),
            "mismatch",
            Level::Error,
        ));
        d.labels
            .push(Label::expected(Some(Span::from_size(7, 3)), "declared i64"));
        let out = render_to_string(d);
        assert!(out.contains("Expected") && !out.contains("Note"), "{out}");

        let line = Location::plain("t.dl", 1, 0, "let x: i64 = y;", 0);
        let mut d = Diagnostic::default();
        d.lines.push(line);
        d.labels.push(Label::primary(
            Some(Span::from_size(7, 3)),
            "mismatch",
            Level::Error,
        ));
        d.labels
            .push(Label::found(Some(Span::from_size(13, 1)), "this is i32"));
        let out = render_to_string(d);
        assert!(out.contains("Found") && !out.contains("Error ─"), "{out}");
    }

    /// The legend of a figure does not close the spine while a fix or help follows, and a fix
    /// and the help after it are one blank row apart.
    #[test]
    fn the_spine_runs_on_from_a_legend_to_the_fix_and_help() {
        let mut d = Diagnostic::default();
        d.lines.push(
            Location::builder("t.dl", 1, 0)
                .with_token("aa", 0, TokenKind::Plain)
                .with_token("bb", 3, TokenKind::Plain)
                .with_token("cc", 6, TokenKind::Plain)
                .build(),
        );
        d.labels.push(Label::primary(
            Some(Span::from_size(0, 8)),
            "bad",
            Level::Error,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(3, 2)),
            "second thing",
            Level::Warning,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(6, 2)),
            "third thing",
            Level::Note,
        ));
        d.help.push("the way out".into());
        let out = render_to_string(d);
        assert!(
            !out.contains("╰─2"),
            "the last legend row must not close the spine:\n{out}"
        );
        assert!(out.contains("├─2"), "{out}");
    }

    /// A figure on the primary line may be followed by an earlier source
    /// location (diagnostics render the primary first). Collision badges must
    /// not route vertical ladders through that later-rendered source text.
    #[test]
    fn figure_badges_never_overwrite_a_following_source_row() {
        let function = "func.def @bad_return_annotation(%x: !i32) -> !i32 {";
        let ret = "ctrl.ret %x : !f32";
        let ret_offset = 100usize;

        let mut d = Diagnostic::default();
        d.lines.push(Location::plain("t.dil", 81, 0, function, 0));
        d.lines
            .push(Location::plain("t.dil", 83, ret_offset, ret, ret_offset));
        let group = LabelGroupId::new(1);
        let mut primary = Label::primary(
            Some(Span::from_size(ret_offset, ret.len())),
            "return annotation mismatch",
            Level::Error,
        );
        primary.group = Some(group);
        primary.relation = LabelRelation::GroupAnchor;
        d.labels.push(primary);
        d.labels.push(Label::found(
            Some(Span::from_size(ret_offset + "ctrl.ret ".len(), 2)),
            "returned value has type !i32",
        ));
        d.labels.push(Label::expected(
            Some(Span::from_size(ret_offset + "ctrl.ret %x : ".len(), 4)),
            "annotation declares !f32",
        ));
        d.labels.push(
            Label::secondary(
                Some(Span::from_size(function.rfind("!i32").unwrap(), 4)),
                "parent callable requires !i32 here",
                Level::Note,
            )
            .grouped(group, LabelRelation::GroupChild),
        );

        let out = render_to_string(d);
        assert!(
            out.contains(function),
            "connector routing corrupted the source line:\n{out}"
        );
    }

    /// A single secondary can't cross anything, so Adaptive keeps the classic
    /// inline boxed message.
    #[test]
    fn adaptive_stays_inline_for_single_secondary() {
        let line = Location::builder("t.dl", 1, 0)
            .with_token("aa", 0, TokenKind::Plain)
            .with_token("bb", 3, TokenKind::Plain)
            .build();
        let mut d = Diagnostic::default();
        d.lines.push(line);
        d.labels.push(Label::primary(
            Some(Span::from_size(0, 2)),
            "bad",
            Level::Error,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(3, 2)),
            "note here",
            Level::Note,
        ));

        let out = render_to_string(d);
        assert!(
            out.contains('╭'),
            "a single secondary must stay inline (boxed message):\n{out}"
        );
    }

    /// A declared sequence renders as a numbered timeline whose steps follow
    /// source order (not the error-first line ordering).
    #[test]
    fn sequence_numbers_steps_in_source_order() {
        let mut d = Diagnostic::default();
        d.lines.push(Location::plain("t.dl", 1, 0, "aaa", 0));
        d.lines.push(Location::plain("t.dl", 2, 10, "bbb", 10));
        // Primary is on the later line, but steps must still read top-down.
        d.labels.push(Label::primary(
            Some(Span::from_size(10, 3)),
            "redef",
            Level::Error,
        ));
        let mut first = Label::secondary(Some(Span::from_size(0, 3)), "first step", Level::Note);
        first.relation = LabelRelation::SequenceStep;
        d.labels.push(first);
        let mut second = Label::secondary(Some(Span::from_size(10, 3)), "second step", Level::Note);
        second.relation = LabelRelation::SequenceStep;
        d.labels.push(second);

        let out = render_to_string(d);
        let first_pos = out.find("first step").expect("step 1 rendered");
        let second_pos = out.find("second step").expect("step 2 rendered");
        assert!(
            first_pos < second_pos,
            "sequence steps must be numbered in source order:\n{out}"
        );
    }

    /// Deleting a whole line (span includes its newline) removes it from the
    /// diff — a `−` row with no matching `+` row, not a re-added blank line.
    #[test]
    fn deleting_a_line_removes_it_from_the_diff() {
        let mut d = Diagnostic::default();
        d.lines.push(Location::plain("t.dl", 1, 0, "keep;", 0));
        d.lines.push(Location::plain("", 2, 6, "drop;", 6));
        d.lines.push(Location::plain("", 3, 12, "keep2;", 12));
        d.labels.push(Label::primary(
            Some(Span::from_size(6, 5)),
            "dead",
            Level::Warning,
        ));
        d.fixit.push(Fix::delete(Span::new(6, 12), Some("remove")));

        let out = render_to_string_full(d);
        assert!(out.contains("┃− drop;"), "removed line not shown:\n{out}");
        assert!(
            !out.contains("┃+ drop;"),
            "deleted line should not reappear as an addition:\n{out}"
        );
    }

    /// A small single-line replace renders as a compact `old → new` transform
    /// under `Auto`, not a two-row block diff.
    #[test]
    fn small_replace_renders_as_inline_transform() {
        let line = Location::plain("t.dl", 1, 0, "%x = arith.constant 42;", 0);
        let span = Span::from_size(5, "arith.constant".len());
        let mut d = Diagnostic::default();
        d.lines.push(line);
        d.labels
            .push(Label::primary(Some(span), "deprecated", Level::Warning));
        d.fixit
            .push(Fix::replace(span, "arith.const", Some("canonical")));

        let out = render_to_string(d);
        assert!(
            out.contains("arith.constant → arith.const"),
            "small replace should show an inline transform:\n{out}"
        );
        assert!(
            !out.contains("┃−"),
            "small replace should not use a block diff:\n{out}"
        );
    }

    use unicode_width::UnicodeWidthStr;

    /// Adjacent 1-char numbered spans disambiguate with a right-ladder (`╰ n`)
    /// instead of digits that would read as one number.
    #[test]
    fn adjacent_narrow_badges_use_a_ladder() {
        let mut d = Diagnostic::default();
        d.lines.push(Location::plain("t.dl", 1, 0, "abc", 0));
        d.labels.push(Label::primary(
            Some(Span::from_size(0, 3)),
            "bad",
            Level::Error,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(0, 1)),
            "one",
            Level::Note,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(1, 1)),
            "two",
            Level::Note,
        ));
        d.labels.push(Label::secondary(
            Some(Span::from_size(2, 1)),
            "three",
            Level::Note,
        ));

        let out = render_to_string(d);
        assert!(out.contains("╰ 1"), "ladder elbow missing:\n{out}");
        assert!(out.contains("╰ 3"), "ladder elbow missing:\n{out}");
    }

    /// Expected/found labels underline with their own glyphs (`═` / `╍`).
    #[test]
    fn expected_found_roles_use_distinct_glyphs() {
        let mut d = Diagnostic::default();
        d.lines
            .push(Location::plain("t.dl", 1, 0, "a : f64 -> i32;", 0));
        d.labels.push(Label::primary(
            Some(Span::from_size(0, 1)),
            "bad cast",
            Level::Error,
        ));
        d.labels
            .push(Label::expected(Some(Span::from_size(4, 3)), "expected f64"));
        d.labels
            .push(Label::found(Some(Span::from_size(11, 3)), "found i32"));

        let out = render_to_string(d);
        assert!(out.contains('═'), "expected-role glyph missing:\n{out}");
        assert!(out.contains('╍'), "found-role glyph missing:\n{out}");
    }

    #[test]
    fn window_line_short_text_is_untouched() {
        assert_eq!(window_line("short line", 0, 40), "short line");
    }

    #[test]
    fn window_line_keeps_window_and_ellipsizes_both_sides() {
        let s = "abcdefghijklmnopqrstuvwxyz"; // 26 columns
        let w = window_line(s, 10, 10);
        assert!(w.starts_with('…'), "left cut: {w}");
        assert!(w.ends_with('…'), "right cut: {w}");
        assert!(w.contains('k'), "window centred past the cut: {w}");
        assert!(
            UnicodeWidthStr::width(w.as_str()) <= 10,
            "window must fit the budget: {w}"
        );
    }

    #[test]
    fn window_diff_rows_windows_wide_pair_around_the_change() {
        let pad = "a".repeat(40);
        let before = vec![(1u32, format!("let x = f({pad}, old_name);"))];
        let after = vec![(1u32, format!("let x = f({pad}, new_name);"))];
        let (bw, aw) = window_diff_rows(&before, &after, 40);
        assert!(
            bw[0].1.contains("old_name"),
            "edit kept in view: {}",
            bw[0].1
        );
        assert!(
            aw[0].1.contains("new_name"),
            "edit kept in view: {}",
            aw[0].1
        );
        assert!(
            UnicodeWidthStr::width(bw[0].1.as_str()) <= 40,
            "{}",
            bw[0].1
        );
        assert!(bw[0].1.starts_with('…'), "long prefix elided: {}", bw[0].1);
    }

    #[test]
    fn replacement_preview_is_applied_once() {
        let line = Location::plain("t.dl", 1, 0, "%x = arith.constant 42;", 0);
        let span = Span::from_size(5, "arith.constant".len());
        let fix = Fix::replace(span, "arith.const", Some("canonical spelling"));
        let (_, before, after) = preview_fix(&[line], &fix, Some(span)).unwrap();
        assert_eq!(before, "%x = arith.constant 42;");
        assert_eq!(after, "%x = arith.const 42;");
    }

    #[test]
    fn alternative_fixes_do_not_interfere() {
        let line = Location::plain("t.dl", 1, 0, "%mask = 0q1010;", 0);
        let binary = Fix::replace(Span::from_size(9, 1), "b", Some("binary"));
        let decimal = Fix::replace(Span::from_size(8, 6), "10", Some("decimal"));
        let (_, _, binary_after) = preview_fix(&[line.clone()], &binary, None).unwrap();
        let (_, _, decimal_after) = preview_fix(&[line], &decimal, None).unwrap();
        assert_eq!(binary_after, "%mask = 0b1010;");
        assert_eq!(decimal_after, "%mask = 10;");
    }

    #[test]
    fn rendered_replacement_has_separate_before_and_after_lines() {
        let line = Location::plain("t.dl", 1, 0, "%x = arith.constant 42;", 0);
        let span = Span::from_size(5, "arith.constant".len());
        let mut diagnostic = Diagnostic::default();
        diagnostic.lines.push(line);
        diagnostic
            .labels
            .push(Label::primary(Some(span), "deprecated", Level::Warning));
        diagnostic.fixit.push(Fix::replace(
            span,
            "arith.const",
            Some("canonical spelling"),
        ));
        let output = render_to_string_full(diagnostic);
        assert!(output.contains("┃− %x = arith.constant 42;"), "{output}");
        assert!(output.contains("┃+ %x = arith.const 42;"), "{output}");
        assert!(!output.contains("arith.constantarith.const"), "{output}");
    }

    #[test]
    fn short_insertion_is_rendered_inline() {
        let line = Location::plain("t.dl", 1, 0, "func @f({", 0);
        let span = Span::from_size(8, 1);
        let mut diagnostic = Diagnostic::default();
        diagnostic.lines.push(line);
        diagnostic.labels.push(Label::primary(
            Some(span),
            "missing delimiter",
            Level::Error,
        ));
        diagnostic
            .fixit
            .push(Fix::insert(8, ")", Some("insert it")));

        let output = render_to_string(diagnostic);
        assert!(output.contains("╰─+)"), "{output}");
        assert!(!output.contains("┃−"), "{output}");
    }

    #[test]
    fn unicode_marker_splitting_preserves_source_spacing() {
        let source = "%résultat = custom.op \"λ-value\" : !str;";
        let start = source.find("λ-value").unwrap();
        let span = Span::from_size(start, "λ-value".len());
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("t.dl", 1, 0, source, 0));
        diagnostic
            .labels
            .push(Label::primary(Some(span), "invalid value", Level::Error));

        let output = render_to_string(diagnostic);
        assert!(output.contains(source), "{output}");
        assert!(output.contains("[t.dl:1:24]"), "{output}");
        assert!(!output.contains("\" λ-value \""), "{output}");
        let underline = output.lines().find(|line| line.contains('^')).unwrap();
        assert_eq!(
            underline
                .chars()
                .filter(|character| *character == '^')
                .count(),
            7
        );
    }

    #[test]
    fn alternative_fix_blocks_align_and_close_their_connectors() {
        let line = Location::plain("t.dl", 1, 0, "%mask = 0q1010;", 0);
        let span = Span::from_size(9, 1);
        let mut diagnostic = Diagnostic::default();
        diagnostic.lines.push(line);
        diagnostic
            .labels
            .push(Label::primary(Some(span), "unknown base", Level::Error));
        diagnostic
            .fixit
            .push(Fix::replace(span, "b", Some("write in binary")));
        diagnostic.fixit.push(Fix::replace(
            Span::from_size(8, 6),
            "10",
            Some("write in decimal"),
        ));

        let output = render_to_string_full(diagnostic);
        assert!(output.contains("┃+ %mask = 0b1010;"), "{output}");
        assert!(output.contains("┃+ %mask = 10;"), "{output}");
        assert!(output.contains("├─┤ write in binary"), "{output}");
        assert!(output.contains("╰─┤ write in decimal"), "{output}");
        assert!(!output.trim_end().ends_with('│'), "{output}");
    }

    #[test]
    fn notes_and_help_share_one_continuous_spine() {
        let line = Location::plain("t.dl", 1, 0, "broken", 0);
        let span = Span::from_size(0, 6);
        let mut diagnostic = Diagnostic::default();
        diagnostic.lines.push(line);
        diagnostic
            .labels
            .push(Label::primary(Some(span), "invalid", Level::Error));
        diagnostic.notes.push("context".into());
        diagnostic.help.push("repair it".into());

        let output = render_to_string(diagnostic);
        // Boxes attach at mid-height with a `┤` T (like fixes); the ruler spine
        // stays continuous from the note down to the help.
        assert!(output.contains("╭─ Note"), "{output}");
        assert!(
            output.contains("├─┤"),
            "note T-connector missing:\n{output}"
        );
        assert!(output.contains("╭─ Help"), "{output}");
        assert!(
            output.contains("╰─┤"),
            "help T-connector missing:\n{output}"
        );

        let lines: Vec<_> = output.lines().collect();
        let note_connector = lines.iter().position(|line| line.contains("├─┤")).unwrap();
        let help_connector = lines.iter().position(|line| line.contains("╰─┤")).unwrap();
        let ruler_column = lines[note_connector]
            .chars()
            .position(|ch| ch == '├')
            .unwrap();
        for line in &lines[note_connector + 1..help_connector] {
            assert_eq!(
                line.chars().nth(ruler_column),
                Some('│'),
                "ruler gap between Note and Help:\n{output}"
            );
        }
    }

    #[test]
    fn grouped_children_render_as_a_compact_tree() {
        let group = LabelGroupId::new(0);
        let mut primary = Label::primary(
            Some(Span::from_size(5, 4)),
            "wrong argument count",
            Level::Error,
        );
        primary.group = Some(group);
        primary.relation = LabelRelation::GroupAnchor;
        let child = |span, message, level| {
            Label::secondary(Some(span), message, level).grouped(group, LabelRelation::GroupChild)
        };
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("t.dl", 1, 0, "call @add(%a, %b, %c)", 0));
        diagnostic.labels.push(primary);
        diagnostic
            .labels
            .push(child(Span::from_size(10, 2), "first argument", Level::Note));
        diagnostic.labels.push(child(
            Span::from_size(18, 2),
            "unexpected argument",
            Level::Error,
        ));

        let output = render_to_string(diagnostic);
        assert!(output.contains("├─ first argument"), "{output}");
        assert!(output.contains("╰─ unexpected argument"), "{output}");
        assert!(!output.contains("╭─ Note"), "{output}");
    }

    #[test]
    fn multiline_primary_span_renders_a_gutter_bracket() {
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("t.dl", 1, 0, "call(", 0));
        diagnostic
            .lines
            .push(Location::plain("", 2, 6, "  value)", 6));
        diagnostic.labels.push(Label::primary(
            Some(Span::new(0, 14)),
            "invalid call",
            Level::Error,
        ));

        let output = render_to_string(diagnostic);
        assert!(output.contains("call("), "{output}");
        assert!(output.contains("value)"), "{output}");
        // A span over two lines is a gutter bracket, not a caret on every line.
        assert!(output.contains('╭'), "bracket top missing:\n{output}");
        assert!(output.contains('╰'), "bracket bottom missing:\n{output}");
    }

    #[test]
    fn narrow_terminal_wraps_without_exceeding_its_width() {
        let source = "界界 call @function_with_a_long_name(%argument)";
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("narrow.dl", 1, 0, source, 0));
        diagnostic.labels.push(Label::primary(
            Some(Span::from_size(7, 31)),
            "a deliberately long diagnostic message that must wrap safely",
            Level::Error,
        ));
        diagnostic
            .notes
            .push("additional context that also needs wrapping".into());

        let output = render_to_string_width(diagnostic, 40);
        for line in output.lines() {
            assert!(
                unicode_width::UnicodeWidthStr::width(line) <= 40,
                "line exceeds terminal width: {line:?}\n{output}"
            );
        }
    }

    #[test]
    fn multiline_replacement_renders_as_one_diff_block() {
        let lines = vec![
            Location::plain("t.dl", 1, 0, "foo(", 0),
            Location::plain("", 2, 5, "  old", 5),
            Location::plain("", 3, 11, ")", 11),
        ];
        let replacement = Fix::replace(Span::new(0, 12), "bar()", Some("simplify call"));
        let preview = preview_fix_block(&lines, &replacement, None).unwrap();
        assert_eq!(
            preview.before,
            vec![
                (1, "foo(".to_string()),
                (2, "  old".to_string()),
                (3, ")".to_string())
            ]
        );
        assert_eq!(preview.after, vec![(1, "bar()".to_string())]);

        let mut diagnostic = Diagnostic::default();
        diagnostic.lines.extend(lines);
        diagnostic.labels.push(Label::primary(
            Some(Span::from_size(0, 4)),
            "replace call",
            Level::Error,
        ));
        diagnostic.fixit.push(replacement);
        let output = render_to_string(diagnostic);
        assert!(output.contains("1 ┃− foo("), "{output}");
        assert!(output.contains("2 ┃−   old"), "{output}");
        assert!(output.contains("3 ┃− )"), "{output}");
        assert!(output.contains("1 ┃+ bar()"), "{output}");
    }

    #[test]
    fn snapshot_replacement_with_suggestion_box() {
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("t.dl", 1, 0, "%mask = 0q;", 0));
        diagnostic.labels.push(Label::primary(
            Some(Span::from_size(9, 1)),
            "unknown base",
            Level::Error,
        ));
        diagnostic
            .fixit
            .push(Fix::replace(Span::from_size(9, 1), "b", Some("binary")));

        let output = render_to_string_full(diagnostic);
        assert_eq!(
            output,
            concat!(
                "error: unknown base\n",
                "   ├─[t.dl:1:10]\n",
                "   │\n",
                " 1 | %mask = 0q;\n",
                "   ┆          ^\n",
                "   │\n",
                " 1 ┃− %mask = 0q;\n",
                " 1 ┃+ %mask = 0b;\n",
                "   │\n",
                "   │ ╭─ Suggested ────╮\n",
                "   ╰─┤ binary         │\n",
                "     ╰────────────────╯",
            )
        );
    }

    #[test]
    fn fix_box_has_a_connected_spacer_after_diff() {
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("t.dl", 1, 0, "old", 0));
        diagnostic.labels.push(Label::primary(
            Some(Span::from_size(0, 3)),
            "replace",
            Level::Error,
        ));
        diagnostic
            .fixit
            .push(Fix::replace(Span::from_size(0, 3), "new", Some("use new")));

        let output = render_to_string_full(diagnostic);
        assert!(
            output.contains("┃+ new\n   │\n   │ ╭─ Suggested"),
            "{output}"
        );
        assert!(output.contains("   ╰─┤ use new"), "{output}");
    }

    #[test]
    fn diff_background_connects_line_number_to_ruler() {
        let mut terminal = Terminal::with_width(40);
        let mut cursor = CursorState {
            x: 0,
            y: 0,
            ruler_start: 1,
            ruler_end: 3,
            content_start: 5,
            content_end: 40,
            number_width: 1,
            airy: false,
            more_below: false,
        };
        render_diff_row(&mut terminal, &mut cursor, 1, '−', "old", false);

        for column in cursor.ruler_start..=cursor.ruler_end {
            let cell = terminal.get(column as usize, 0).unwrap();
            assert!(
                cell.style.bg().is_some(),
                "missing diff background at gutter column {column}"
            );
        }
    }

    #[test]
    fn annotation_box_keeps_natural_single_line_width() {
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("t.dl", 1, 0, "%left, %right", 0));
        diagnostic.labels.push(Label::primary(
            Some(Span::from_size(0, 6)),
            "type mismatch",
            Level::Error,
        ));
        diagnostic.labels.push(Label::secondary(
            Some(Span::from_size(7, 6)),
            "right value is `!f32`",
            Level::Error,
        ));

        let output = render_to_string(diagnostic);
        assert!(output.contains("right value is `!f32`"), "{output}");
        assert!(!output.contains("right value is\n"), "{output}");
    }

    #[test]
    fn tabs_use_stable_source_tab_stops() {
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("tabs.dl", 1, 0, "\tλ-value", 0));
        diagnostic.labels.push(Label::primary(
            Some(Span::from_size(1, "λ".len())),
            "invalid value",
            Level::Error,
        ));

        let output = render_to_string(diagnostic);
        assert!(output.contains("[tabs.dl:1:5]"), "{output}");
        assert!(output.contains("|     λ-value"), "{output}");
        assert!(!output.contains('\t'), "{output:?}");
    }

    #[test]
    fn crlf_is_split_without_rendering_carriage_returns() {
        let source = "first\r\n\tbad";
        let bad = source.find("bad").unwrap();
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("crlf.dl", 1, 0, source, 0));
        diagnostic.labels.push(Label::primary(
            Some(Span::from_size(bad, 3)),
            "invalid",
            Level::Error,
        ));

        let output = render_to_string(diagnostic);
        assert!(output.contains("[crlf.dl:2:5]"), "{output}");
        assert!(!output.contains('\r'), "{output:?}");
    }

    #[test]
    fn source_qualified_labels_render_separate_file_sections() {
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("a.dl", 3, 0, "use @item", 0));
        diagnostic
            .lines
            .push(Location::plain("b.dl", 9, 0, "def @item", 0));
        diagnostic.labels.push(Label::primary_in(
            "a.dl",
            Span::from_size(4, 5),
            "unavailable item",
            Level::Error,
        ));
        diagnostic.labels.push(Label::secondary_in(
            "b.dl",
            Span::from_size(4, 5),
            "defined here",
            Level::Note,
        ));

        let output = render_to_string(diagnostic);
        assert!(output.contains("[a.dl:3:5]"), "{output}");
        assert!(output.contains("[b.dl:9:1]"), "{output}");
        assert!(output.contains("├─[b.dl:9:1]"), "{output}");
        assert!(output.contains("use @item"), "{output}");
        assert!(output.contains("def @item"), "{output}");
    }

    #[test]
    fn stress_unicode_spans_and_terminal_widths_do_not_panic_or_overrun() {
        let alphabet = ['a', ' ', '\t', 'λ', '界', '🙂', '\u{301}'];
        let mut seed = 0x5eed_u64;
        for case in 0..128 {
            let mut source = String::new();
            for _ in 0..24 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                source.push(alphabet[(seed as usize) % alphabet.len()]);
            }
            let boundaries: Vec<usize> = source
                .char_indices()
                .map(|(index, _)| index)
                .chain(std::iter::once(source.len()))
                .collect();
            let start_index = case % (boundaries.len() - 1);
            let start = boundaries[start_index];
            let end = boundaries[(start_index + 1).min(boundaries.len() - 1)];
            let mut diagnostic = Diagnostic::default();
            diagnostic
                .lines
                .push(Location::plain("stress.dl", 1, 0, source.clone(), 0));
            diagnostic.labels.push(Label::primary(
                Some(Span::new(start, end)),
                "randomized Unicode diagnostic message",
                Level::Error,
            ));
            let width = 40 + (case % 41) as u16;
            let output = render_to_string_width(diagnostic, width);
            for line in output.lines() {
                assert!(
                    unicode_width::UnicodeWidthStr::width(line) <= width as usize,
                    "case {case}, width {width}, line {line:?}"
                );
            }
        }
    }

    #[test]
    fn source_qualified_fix_previews_each_file_deterministically() {
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("a.dl", 1, 0, "old", 0));
        diagnostic
            .lines
            .push(Location::plain("b.dl", 1, 0, "old", 0));
        diagnostic.labels.push(Label::primary_in(
            "a.dl",
            Span::new(0, 3),
            "rename",
            Level::Error,
        ));
        diagnostic.fixit.push(
            Fix::new(Some("rename both"), Confidence::VeryHigh)
                .with_edit_in(
                    "b.dl",
                    Edit::Replace {
                        span: Span::new(0, 3),
                        text: "new".into(),
                        relative: false,
                    },
                )
                .with_edit_in(
                    "a.dl",
                    Edit::Replace {
                        span: Span::new(0, 3),
                        text: "new".into(),
                        relative: false,
                    },
                ),
        );
        let output = render_to_string(diagnostic);
        assert_eq!(output.matches("┃+ new").count(), 2, "{output}");
        let source_headers: Vec<_> = output.lines().filter(|line| line.contains("→ ")).collect();
        assert_eq!(source_headers.len(), 2, "{output}");
        assert!(
            source_headers.iter().all(|line| line.contains("├─→")),
            "every diff source header must branch continuously from the ruler:\n{output}"
        );
    }

    #[test]
    fn cross_line_replace_and_insert_fixes_render_line_numbered_diffs() {
        let mut d = Diagnostic::default();
        // Line 4: `for e in x {` (bytes 0..12, `e` at 4..5)
        // Line 5: `e = f(e)`     (bytes 20..28, `e` at 20..21)
        d.lines
            .push(Location::plain("main.dk", 5, 20, "e = f(e)", 20));
        d.lines
            .push(Location::plain("main.dk", 4, 0, "for e in x {", 0));
        d.labels.push(Label::primary(
            Some(Span::new(20, 21)),
            "e can't be assigned",
            Level::Error,
        ));
        d.labels.push(Label::secondary(
            Some(Span::new(4, 5)),
            "e is bound read-only here",
            Level::Note,
        ));
        d.fixit.push(
            Fix::replace(Span::new(4, 5), "&e", Some("borrow e mutably with &"))
                .with_confidence(Confidence::High),
        );
        d.fixit.push(
            Fix::insert(4, "inout ", Some("borrow e mutably with inout"))
                .with_confidence(Confidence::Medium),
        );
        let out = render_to_string(d);
        assert!(
            out.contains("4 ┃− for e in x {")
                && out.contains("4 ┃+ for &e in x {")
                && out.contains("4 ┃+ for inout e in x {")
                && !out.contains("╰─+")
                && !out.contains("e → &e"),
            "cross-line fixes must render line-numbered diffs, got:\n{out}"
        );
    }
}
