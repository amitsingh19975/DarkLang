use clap::Parser;
use dark_lang_diagnostics::{
    basic::{DiagnosticBuilder, Fix},
    consumer::{ColorChoice, StreamConsumer},
    converter::LocationConverter,
    emitter::Emitter,
    location::{Location, LocationBuilder},
    span::Span,
};

#[derive(Parser)]
#[command(name = "dark")]
#[command(about = "My programming language compiler")]
struct Args {
    /// Input source file
    input: String,
}

struct Converter {
    source: String,
}

impl Converter {
    fn new(source: String) -> Self {
        Self { source }
    }

    /// Get the line number for a byte offset
    fn line_for_offset(&self, offset: usize) -> u32 {
        self.source[..offset].matches('\n').count() as u32 + 1
    }

    /// Get the start byte offset of a line (1-indexed)
    fn line_start(&self, line: u32) -> usize {
        if line == 1 {
            return 0;
        }
        self.source
            .match_indices('\n')
            .nth((line - 2) as usize)
            .map(|(idx, _)| idx + 1)
            .unwrap_or(0)
    }

    /// Get the text of a line (1-indexed)
    fn get_line(&self, line: u32) -> &str {
        let start = self.line_start(line);
        let end = self.source[start..]
            .find('\n')
            .map(|pos| start + pos)
            .unwrap_or(self.source.len());
        &self.source[start..end]
    }
}

impl LocationConverter for Converter {
    type LocT = Span;

    fn convert(
        &self,
        loc: Self::LocT,
        _builder: &mut DiagnosticBuilder<Self::LocT>,
    ) -> (Location, Span) {
        let line = self.line_for_offset(loc.start());
        let line_text = self.get_line(line);

        // OPTION 1: Plain version (no syntax highlighting)
        // let location = Location::plain("input.txt", line as usize, line_text, loc.start());

        // OPTION 2: Tokenized version (with syntax highlighting)
        // Uncomment this instead:
        let mut loc_builder = Location::builder("input.txt", line as usize);
        self.tokenize_line(line_text, self.line_start(line), &mut loc_builder);
        let location = loc_builder.build();

        // Return absolute span (not relative to line)
        (location, loc)
    }
}

impl Converter {
    /// Tokenize the line with syntax highlighting
    /// Note: No special marker handling - diagnostic renderer handles error highlighting
    fn tokenize_line(&self, line_text: &str, line_start: usize, builder: &mut LocationBuilder) {
        let mut pos = 0;
        let chars: Vec<char> = line_text.chars().collect();

        while pos < chars.len() {
            let offset = line_start + pos;
            let ch = chars[pos];

            // Whitespace
            if ch.is_whitespace() {
                let start = pos;
                while pos < chars.len() && chars[pos].is_whitespace() {
                    pos += 1;
                }
                let text: String = chars[start..pos].iter().collect();
                builder.add_plain(text, line_start + start);
                continue;
            }

            // Keywords and identifiers
            if ch.is_alphabetic() || ch == '_' {
                let start = pos;
                while pos < chars.len() && (chars[pos].is_alphanumeric() || chars[pos] == '_') {
                    pos += 1;
                }
                let text: String = chars[start..pos].iter().collect();

                match text.as_str() {
                    // Keywords
                    "fn" | "let" | "if" | "else" | "for" | "while" | "return" | "struct"
                    | "enum" | "impl" | "trait" | "pub" | "use" | "mod" | "const" | "static"
                    | "mut" | "ref" | "match" => {
                        builder.add_keyword(text, line_start + start);
                    }
                    // Types
                    "i32" | "u32" | "i64" | "u64" | "f32" | "f64" | "bool" | "String" | "Vec"
                    | "Option" | "Result" => {
                        builder.add_type(text, line_start + start);
                    }
                    // Regular identifier
                    _ => {
                        // Check if it's a function call (followed by '(')
                        let next_non_space = chars[pos..].iter().position(|&c| !c.is_whitespace());
                        if let Some(idx) = next_non_space {
                            if pos + idx < chars.len() && chars[pos + idx] == '(' {
                                builder.add_function(text, line_start + start);
                            } else {
                                builder.add_identifier(text, line_start + start);
                            }
                        } else {
                            builder.add_identifier(text, line_start + start);
                        }
                    }
                }
                continue;
            }

            // String literals
            if ch == '"' {
                let start = pos;
                pos += 1;
                while pos < chars.len() && chars[pos] != '"' {
                    if chars[pos] == '\\' && pos + 1 < chars.len() {
                        pos += 2;
                    } else {
                        pos += 1;
                    }
                }
                if pos < chars.len() {
                    pos += 1;
                }
                let text: String = chars[start..pos].iter().collect();
                builder.add_string(text, line_start + start);
                continue;
            }

            // Numbers
            if ch.is_numeric() {
                let start = pos;
                while pos < chars.len() && (chars[pos].is_numeric() || chars[pos] == '.') {
                    pos += 1;
                }
                let text: String = chars[start..pos].iter().collect();
                builder.add_number(text, line_start + start);
                continue;
            }

            // Comments
            if ch == '/' && pos + 1 < chars.len() && chars[pos + 1] == '/' {
                let text: String = chars[pos..].iter().collect();
                builder.add_comment(text, line_start + pos);
                break;
            }

            // Punctuation
            let text = ch.to_string();
            builder.add_punctuation(text, offset);
            pos += 1;
        }
    }
}

fn main() {
    let source = r#"fn process(value: String) {
    let x = 5;
    println!("Hello");
}"#;

    let consumer = StreamConsumer::stderr(ColorChoice::Auto);
    let converter = Converter::new(source.to_string());

    // Example: Create diagnostic for error at "5"
    let error_span = Span::new(42, 43); // Absolute byte offset of "5"

    let emitter = Emitter::new(&consumer, Box::new(converter));
    emitter
        .error(Span::from_size(3, 5), "Lorem Ipsum is simply dummy text of the printing and typesetting industry. Lorem Ipsum has been the industry's standard dummy text ever since the 1500s, when an unknown printer took a galley of type and scrambled it to make a type specimen book. It has survived not only five centuries, but also the leap into electronic typesetting, remaining essentially unchanged. It was popularised in the 1960s with the release of Letraset sheets containing Lorem Ipsum passages, and more recently with desktop publishing software like Aldus PageMaker including versions of Lorem Ipsum.")
        .code("E0123")
        .begin_annotation()
        .error(None, "This is an error annotation")
        .end_annotation()
        .note("This is a orphan note")
        .fixit(Fix::replace(
            Span::from_size(13, 4),
            "Test",
            Some("Replace it with this"),
        ))
        .emit()
        .unwrap();

    // Convert returns:
    // - location: syntax-highlighted line (or plain)
    // - loc: absolute span for error marker (diagnostic handles highlighting)
    // let (location, marker_span) = converter.convert(error_span, &mut builder);

    // The diagnostic renderer will:
    // 1. Display the syntax-highlighted line from `location`
    // 2. Use `marker_span` to draw red/bold carets (^^^) at the error position
    // 3. No need for TokenKind::Marker - renderer handles it
}
