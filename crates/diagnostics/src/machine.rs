use serde::Serialize;
use serde_json::json;
use std::{io::Write, sync::Mutex};

use crate::{
    basic::{Diagnostic, Edit, Label},
    consumer::Consumer,
    location::Location,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachineFormat {
    Json,
    Lsp,
    Sarif,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MachineDiagnostic {
    pub code: Option<String>,
    pub labels: Vec<MachineLabel>,
    pub fixes: Vec<MachineFix>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MachineLabel {
    pub source: String,
    pub start: usize,
    pub end: usize,
    pub level: String,
    pub primary: bool,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MachineFix {
    pub description: Option<String>,
    pub confidence: String,
    pub applicability: String,
    pub edits: Vec<MachineEdit>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MachineEdit {
    Insert {
        source: Option<String>,
        start: u32,
        end: u32,
        text: String,
    },
    Replace {
        source: Option<String>,
        start: usize,
        end: usize,
        text: String,
    },
    Delete {
        source: Option<String>,
        start: usize,
        end: usize,
    },
}

pub struct MachineConsumer {
    writer: Mutex<Box<dyn Write + Send>>,
    format: MachineFormat,
}

impl MachineConsumer {
    pub fn new(writer: impl Write + Send + 'static, format: MachineFormat) -> Self {
        Self {
            writer: Mutex::new(Box::new(writer)),
            format,
        }
    }
}

impl Consumer for MachineConsumer {
    fn consume(&self, diagnostic: Diagnostic) -> std::io::Result<()> {
        let serialized = match self.format {
            MachineFormat::Json => to_json(&diagnostic),
            MachineFormat::Lsp => to_lsp_json(&diagnostic),
            MachineFormat::Sarif => to_sarif_json(&diagnostic),
        };
        writeln!(
            self.writer.lock().expect("machine output lock"),
            "{serialized}"
        )
    }

    fn flush(&self) -> std::io::Result<()> {
        self.writer.lock().expect("machine output lock").flush()
    }
}

fn source_for<'a>(diagnostic: &'a Diagnostic, label: &'a Label) -> &'a str {
    label.source().unwrap_or_else(|| {
        label
            .span()
            .and_then(|span| {
                diagnostic
                    .lines
                    .iter()
                    .find(|line| line.span().contains(&span))
            })
            .map(|line| line.filename.as_str())
            .unwrap_or("")
    })
}

fn line_text(line: &Location) -> String {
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

fn lsp_position(diagnostic: &Diagnostic, label: &Label) -> (u32, usize, u32, usize) {
    let span = label.span().unwrap_or_default();
    let source = source_for(diagnostic, label);
    let start = offset_position(diagnostic, source, span.start());
    let end = offset_position(diagnostic, source, span.end());
    match (start, end) {
        (Some((start_line, start_column)), Some((end_line, end_column))) => {
            (start_line, start_column, end_line, end_column)
        }
        _ => (0, span.start(), 0, span.end()),
    }
}

fn offset_position(diagnostic: &Diagnostic, source: &str, offset: usize) -> Option<(u32, usize)> {
    let mut active_source = String::new();
    let mut found = None;
    for line in &diagnostic.lines {
        if !line.filename.is_empty() {
            active_source.clear();
            active_source.push_str(line.filename.as_str());
        }
        let span = line.span();
        if active_source == source && span.start() <= offset && offset <= span.end() {
            found = Some(line);
            break;
        }
    }
    let line = found?;
    let text = line_text(line);
    let byte = offset
        .saturating_sub(line.line_caret as usize)
        .min(text.len());
    if !text.is_char_boundary(byte) {
        return None;
    }
    Some((
        line.line.saturating_sub(1),
        text[..byte].encode_utf16().count(),
    ))
}

pub fn to_json(diagnostic: &Diagnostic) -> String {
    serde_json::to_string(&MachineDiagnostic::from(diagnostic))
        .expect("machine diagnostic contains only serializable values")
}

impl From<&Diagnostic> for MachineDiagnostic {
    fn from(diagnostic: &Diagnostic) -> Self {
        let labels = diagnostic
            .labels
            .iter()
            .map(|label| {
                let span = label.span().unwrap_or_default();
                MachineLabel {
                    source: source_for(diagnostic, label).to_owned(),
                    start: span.start(),
                    end: span.end(),
                    level: label.level().as_str().to_owned(),
                    primary: label.is_primary(),
                    message: label.message().to_plain_string(),
                }
            })
            .collect::<Vec<_>>();
        let fixes = diagnostic
            .fixit
            .iter()
            .map(|fix| {
                let edits = fix
                    .edits()
                    .enumerate()
                    .map(|(index, edit)| match edit {
                        Edit::Insert { at, text, .. } => MachineEdit::Insert {
                            source: fix.edit_source(index).map(str::to_owned),
                            start: *at,
                            end: *at,
                            text: text.to_string(),
                        },
                        Edit::Replace { span, text, .. } => MachineEdit::Replace {
                            source: fix.edit_source(index).map(str::to_owned),
                            start: span.start(),
                            end: span.end(),
                            text: text.to_string(),
                        },
                        Edit::Delete { span, .. } => MachineEdit::Delete {
                            source: fix.edit_source(index).map(str::to_owned),
                            start: span.start(),
                            end: span.end(),
                        },
                    })
                    .collect::<Vec<_>>();
                MachineFix {
                    description: fix.description().map(|value| value.to_plain_string()),
                    confidence: fix.confidence().as_str().to_owned(),
                    applicability: format!("{:?}", fix.applicability()),
                    edits,
                }
            })
            .collect::<Vec<_>>();
        Self {
            code: diagnostic.code.as_ref().map(|code| code.to_plain_string()),
            labels,
            fixes,
        }
    }
}

pub fn to_lsp_json(diagnostic: &Diagnostic) -> String {
    let Some(primary) = diagnostic.primary_label() else {
        return "null".to_owned();
    };
    let (start_line, start_character, end_line, end_character) = lsp_position(diagnostic, primary);
    let severity = match primary.level() {
        crate::basic::Level::Fatal | crate::basic::Level::Error | crate::basic::Level::Panic => 1,
        crate::basic::Level::Warning => 2,
        crate::basic::Level::Note => 3,
        crate::basic::Level::Help => 4,
    };
    json!({
        "uri": source_for(diagnostic, primary),
        "range": {
            "start": { "line": start_line, "character": start_character },
            "end": { "line": end_line, "character": end_character },
        },
        "severity": severity,
        "message": primary.message().to_plain_string(),
    })
    .to_string()
}

pub fn to_sarif_json(diagnostic: &Diagnostic) -> String {
    let Some(primary) = diagnostic.primary_label() else {
        return "{\"version\":\"2.1.0\",\"runs\":[]}".to_owned();
    };
    let (line, character, end_line, end_character) = lsp_position(diagnostic, primary);
    let level = match primary.level() {
        crate::basic::Level::Fatal | crate::basic::Level::Error | crate::basic::Level::Panic => {
            "error"
        }
        crate::basic::Level::Warning => "warning",
        _ => "note",
    };
    json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": { "driver": { "name": "dark-lang" } },
            "results": [{
                "ruleId": diagnostic.code.as_ref().map(|code| code.to_plain_string()),
                "level": level,
                "message": { "text": primary.message().to_plain_string() },
                "locations": [{ "physicalLocation": {
                    "artifactLocation": { "uri": source_for(diagnostic, primary) },
                    "region": {
                        "startLine": line + 1, "startColumn": character + 1,
                        "endLine": end_line + 1, "endColumn": end_character + 1,
                    }
                }}]
            }]
        }]
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        basic::{Fix, Label, Level},
        location::Location,
        span::Span,
    };

    fn sample() -> Diagnostic {
        let source = "value 🙂";
        let start = source.find('🙂').unwrap();
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("main.dl", 4, 0, source, 0));
        diagnostic.labels.push(Label::primary_in(
            "main.dl",
            Span::from_size(start, '🙂'.len_utf8()),
            "unexpected \"value\"",
            Level::Error,
        ));
        diagnostic.fixit.push(Fix::replace(
            Span::from_size(start, 4),
            "ok",
            Some("replace"),
        ));
        diagnostic
    }

    #[test]
    fn json_contains_structured_labels_and_edits() {
        let output = to_json(&sample());
        let _: serde_json::Value = serde_json::from_str(&output).unwrap();
        assert!(output.contains("\\\"value\\\""), "{output}");
        assert!(output.contains("\"kind\":\"replace\""), "{output}");
        assert!(output.contains("\"source\":\"main.dl\""), "{output}");
    }

    #[test]
    fn lsp_uses_utf16_columns_and_sarif_is_versioned() {
        let diagnostic = sample();
        let lsp = to_lsp_json(&diagnostic);
        let _: serde_json::Value = serde_json::from_str(&lsp).unwrap();
        assert!(lsp.contains("\"line\":3"), "{lsp}");
        assert!(lsp.contains("\"character\":6"), "{lsp}");
        let sarif = to_sarif_json(&diagnostic);
        let _: serde_json::Value = serde_json::from_str(&sarif).unwrap();
        assert!(sarif.contains("\"version\":\"2.1.0\""), "{sarif}");
        assert!(sarif.contains("\"startLine\":4"), "{sarif}");
    }

    #[test]
    fn lsp_range_can_cross_lines_and_counts_utf16() {
        let mut diagnostic = Diagnostic::default();
        diagnostic
            .lines
            .push(Location::plain("main.dl", 1, 0, "a", 0));
        diagnostic.lines.push(Location::plain("", 2, 2, "🙂", 2));
        diagnostic.labels.push(Label::primary_in(
            "main.dl",
            Span::new(0, 6),
            "cross-line",
            Level::Error,
        ));
        let value: serde_json::Value = serde_json::from_str(&to_lsp_json(&diagnostic)).unwrap();
        assert_eq!(value["range"]["start"]["line"], 0);
        assert_eq!(value["range"]["end"]["line"], 1);
        assert_eq!(value["range"]["end"]["character"], 2);
    }
}
