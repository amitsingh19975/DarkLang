use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

pub(crate) const DEFAULT_TAB_WIDTH: usize = 4;

pub(crate) fn width(text: &str, start_column: usize, tab_width: usize) -> usize {
    let tab_width = tab_width.max(1);
    let mut column = start_column;
    for grapheme in UnicodeSegmentation::graphemes(text, true) {
        if grapheme == "\t" {
            column += tab_width - (column % tab_width);
        } else {
            column += UnicodeWidthStr::width(grapheme).max(1);
        }
    }
    column - start_column
}

pub(crate) fn window(
    text: &str,
    start_column: usize,
    max_width: usize,
    tab_width: usize,
) -> (String, usize) {
    let tab_width = tab_width.max(1);
    let mut column = 0usize;
    let mut width = 0usize;
    let mut output = String::new();
    for grapheme in UnicodeSegmentation::graphemes(text, true) {
        let grapheme_width = if grapheme == "\t" {
            tab_width - (column % tab_width)
        } else {
            UnicodeWidthStr::width(grapheme).max(1)
        };
        if column < start_column {
            column += grapheme_width;
            continue;
        }
        if width + grapheme_width > max_width {
            break;
        }
        output.push_str(grapheme);
        width += grapheme_width;
        column += grapheme_width;
    }
    (output, width)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabs_advance_to_the_next_stop() {
        assert_eq!(width("\tx", 0, 4), 5);
        assert_eq!(width("a\tx", 0, 4), 5);
        assert_eq!(width("\tx", 2, 4), 3);
    }

    #[test]
    fn windows_never_split_wide_graphemes() {
        assert_eq!(window("a界b", 0, 2, 4), ("a".to_owned(), 1));
        assert_eq!(window("a界b", 1, 2, 4), ("界".to_owned(), 2));
    }
}
