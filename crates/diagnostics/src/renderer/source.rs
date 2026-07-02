use smallvec::{SmallVec, smallvec};

use crate::location::{Location, Token};

pub(super) fn normalize_newlines(lines: SmallVec<[Location; 1]>) -> SmallVec<[Location; 1]> {
    let mut normalized: SmallVec<[Location; 1]> = smallvec![];
    for line in lines {
        let filename = line.filename;
        let mut line_number = line.line;
        let mut tokens: SmallVec<[Token; 1]> = smallvec![];
        let mut line_caret = line.line_caret;

        for token in line.tokens {
            let mut text = token.text.as_str();
            let mut caret = token.caret;
            while let Some(index) = text.find('\n') {
                let lower = text[..index].strip_suffix('\r').unwrap_or(&text[..index]);
                if !lower.is_empty() {
                    tokens.push(Token {
                        text: lower.into(),
                        caret,
                        kind: token.kind,
                    });
                }
                normalized.push(Location {
                    filename: filename.clone(),
                    line: line_number,
                    line_caret,
                    tokens: std::mem::take(&mut tokens),
                });
                line_number += 1;
                line_caret = caret + index as u32 + 1;
                text = &text[index + 1..];
                caret += index as u32 + 1;
            }
            if !text.is_empty() {
                tokens.push(Token {
                    text: text.into(),
                    caret,
                    kind: token.kind,
                });
            }
        }
        if !tokens.is_empty() {
            normalized.push(Location {
                filename: filename.clone(),
                line: line_number,
                line_caret,
                tokens,
            });
        }
    }
    normalized
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crlf_offsets_remain_byte_accurate() {
        let lines = smallvec![Location::plain("a.dl", 1, 0, "a\r\nb", 0)];
        let normalized = normalize_newlines(lines);
        assert_eq!(normalized.len(), 2);
        assert_eq!(normalized[1].line_caret, 3);
        assert_eq!(normalized[1].tokens[0].text.as_str(), "b");
    }
}
