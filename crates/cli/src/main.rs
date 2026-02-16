use clap::Parser;
use dark_lang_common::{index::Index, number_literal::NumericLiteral, value_store::IntId};
use dark_lang_diagnostics::{
    basic::{Confidence, DiagnosticBuilder, Fix},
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

struct Converter<'a> {
    source: &'a str,
}

impl<'a> Converter<'a> {
    fn new(source: &'a str) -> Self {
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

        // Find the (line-1)th newline and return position after it
        let mut newline_count = 0;
        for (idx, ch) in self.source.char_indices() {
            if ch == '\n' {
                newline_count += 1;
                if newline_count == (line - 1) as usize {
                    return idx + 1; // Position after this newline
                }
            }
        }

        self.source.len()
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

impl<'a> LocationConverter for Converter<'a> {
    type LocT = usize;

    fn convert(
        &self,
        loc: Self::LocT,
        builder: &mut DiagnosticBuilder<Self::LocT>,
    ) -> Option<Span> {
        let loc = loc - self.source.as_ptr() as usize;
        // For a single location (usize), treat it as a zero-width span
        let start_line = self.line_for_offset(loc);

        // Get the line text and register it
        let line_text = self.get_line(start_line);
        let line_start_offset = self.line_start(start_line);

        let mut loc_builder =
            Location::builder("input.txt", start_line as usize, line_start_offset);
        self.tokenize_line(line_text, line_start_offset, &mut loc_builder);

        // Add the line to the diagnostic
        builder.add_line(loc_builder.build());

        // Return a single-character span at this location
        Some(Span::from_size(loc, 1))
    }
}

impl<'a> Converter<'a> {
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
                // builder.add_plain(text, line_start + start);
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
    let source = r#"12.e123"#;
    // println!("TEXT: {}", &source[103..]);
    let consumer = StreamConsumer::stderr(ColorChoice::Auto);
    let converter = Converter::new(source);
    let emitter = Emitter::new(&consumer, &converter);

    let literal = NumericLiteral::lex(&source);
    dbg!(literal);
    if let Some(literal) = literal {
        let result = literal.compute_value(emitter);
        dbg!(result);
    }
}
