use crate::{
    basic::{Edit, Fix},
    location::Location,
    span::Span,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FixPreview {
    pub(super) before: Vec<(u32, String)>,
    pub(super) after: Vec<(u32, String)>,
}

#[cfg(test)]
pub(super) fn preview_fix<'a>(
    lines: &'a [Location],
    fix: &Fix,
    primary: Option<Span>,
) -> Option<(&'a Location, String, String)> {
    let preview = preview_fix_block(lines, fix, primary)?;
    let [(line_number, before)] = preview.before.as_slice() else {
        return None;
    };
    let [(_, after)] = preview.after.as_slice() else {
        return None;
    };
    let line = lines.iter().find(|line| line.line == *line_number)?;
    Some((line, before.clone(), after.clone()))
}

pub(super) fn preview_fix_block(
    lines: &[Location],
    fix: &Fix,
    primary: Option<Span>,
) -> Option<FixPreview> {
    let resolved: Vec<Edit> = fix
        .edits()
        .cloned()
        .map(|edit| resolve_edit(edit, primary))
        .collect::<Option<_>>()?;
    let affected_span = resolved.iter().fold(None, |span: Option<Span>, edit| {
        let edit = edit.span();
        Some(match span {
            Some(span) => Span::new(span.start().min(edit.start()), span.end().max(edit.end())),
            None => edit,
        })
    })?;
    let mut affected: Vec<&Location> = lines
        .iter()
        .filter(|line| {
            line.span().intersects(&affected_span)
                || line.span().contains(&affected_span)
                || affected_span.contains(&line.span())
        })
        .collect();
    affected.sort_by_key(|line| line.line_caret);
    affected.dedup_by_key(|line| line.line_caret);
    let first = *affected.first()?;
    if affected
        .windows(2)
        .any(|pair| pair[1].line != pair[0].line + 1)
    {
        return None;
    }

    let base = first.line_caret as usize;
    let before: Vec<(u32, String)> = affected
        .iter()
        .map(|line| (line.line, location_text(line)))
        .collect();
    let mut source = String::new();
    for (index, line) in affected.iter().enumerate() {
        let expected_offset = line.line_caret as usize - base;
        if source.len() != expected_offset {
            return None;
        }
        source.push_str(&before[index].1);
        if index + 1 < affected.len() {
            source.push('\n');
        }
    }
    // Terminator for the last line, so an edit may consume its newline (e.g. a
    // whole-line deletion). The resulting trailing empty row is dropped below.
    source.push('\n');

    let mut after = source;
    let mut edits = resolved;
    edits.sort_by_key(|edit| std::cmp::Reverse(edit.span().start()));
    let mut previous_start = usize::MAX;
    for edit in edits {
        let span = edit.span();
        if span.end() > previous_start {
            return None;
        }
        previous_start = span.start();
        match edit {
            Edit::Insert { at, text, .. } => {
                let at = (at as usize).checked_sub(base)?;
                if at > after.len() || !after.is_char_boundary(at) {
                    return None;
                }
                after.insert_str(at, text.as_str());
            }
            Edit::Replace { span, text, .. } => {
                let range = span.to_relative(base).as_range();
                if range.end > after.len()
                    || !after.is_char_boundary(range.start)
                    || !after.is_char_boundary(range.end)
                {
                    return None;
                }
                after.replace_range(range, text.as_str());
            }
            Edit::Delete { span, .. } => {
                let range = span.to_relative(base).as_range();
                if range.end > after.len()
                    || !after.is_char_boundary(range.start)
                    || !after.is_char_boundary(range.end)
                {
                    return None;
                }
                after.replace_range(range, "");
            }
        }
    }
    let mut rows: Vec<&str> = after.split('\n').collect();
    // Drop the terminator's trailing empty element (a whole-line deletion leaves
    // no row, rather than a phantom blank line).
    if rows.last() == Some(&"") {
        rows.pop();
    }
    let after = rows
        .iter()
        .enumerate()
        .map(|(index, text)| (first.line + index as u32, text.to_string()))
        .collect();
    Some(FixPreview { before, after })
}

pub(super) fn resolve_edit(mut edit: Edit, primary: Option<Span>) -> Option<Edit> {
    match &mut edit {
        Edit::Insert { at, relative, .. } => {
            if *relative {
                *at = primary?.start_u32().checked_add(*at)?;
            }
            *relative = false;
        }
        Edit::Replace { span, relative, .. } | Edit::Delete { span, relative } => {
            if *relative {
                *span = span.resolve_relative(primary?.start());
            }
            *relative = false;
        }
    }
    Some(edit)
}

pub(super) fn location_text(line: &Location) -> String {
    let mut text = String::new();
    let mut caret = line.line_caret as usize;
    for token in &line.tokens {
        let start = token.caret as usize;
        if start > caret {
            text.push_str(&" ".repeat(start - caret));
        }
        text.push_str(token.text.as_str());
        caret = start + token.text.len();
    }
    text
}
