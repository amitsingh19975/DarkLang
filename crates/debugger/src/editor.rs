//! The prompt's line editor, with the keyboard behaviour of a system text field: word movement, selection, word deletion, kill and yank.

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Space,
    Word,
    Other,
}

fn class(c: char) -> Class {
    if c.is_whitespace() {
        Class::Space
    } else if c.is_alphanumeric() || matches!(c, '_' | '%' | '$' | '@' | '#') {
        Class::Word
    } else {
        Class::Other
    }
}

#[derive(Default)]
pub struct Editor {
    chars: Vec<char>,
    pub cursor: usize,
    /// The other end of the selection (the cursor is one end).
    anchor: Option<usize>,
    kill: String,
}

impl Editor {
    pub fn text(&self) -> String {
        self.chars.iter().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    pub fn len(&self) -> usize {
        self.chars.len()
    }

    pub fn clear(&mut self) {
        self.chars.clear();
        self.cursor = 0;
        self.anchor = None;
    }

    pub fn set(&mut self, text: &str) {
        self.chars = text.chars().collect();
        self.cursor = self.chars.len();
        self.anchor = None;
    }

    /// The text before the cursor.
    pub fn before_cursor(&self) -> String {
        self.chars[..self.cursor].iter().collect()
    }

    /// The selected range, if any.
    pub fn selection(&self) -> Option<(usize, usize)> {
        let a = self.anchor?;
        (a != self.cursor).then(|| (a.min(self.cursor), a.max(self.cursor)))
    }

    fn delete_selection(&mut self) -> bool {
        match self.selection() {
            Some((a, b)) => {
                self.chars.drain(a..b);
                self.cursor = a;
                self.anchor = None;
                true
            }
            None => {
                self.anchor = None;
                false
            }
        }
    }

    /// Types text over the selection.
    pub fn insert_str(&mut self, text: &str) {
        self.delete_selection();
        for (i, c) in text.chars().filter(|c| !c.is_control()).enumerate() {
            self.chars.insert(self.cursor + i, c);
        }
        self.cursor += text.chars().filter(|c| !c.is_control()).count();
    }

    pub fn select_all(&mut self) {
        self.anchor = Some(0);
        self.cursor = self.chars.len();
    }

    fn move_to(&mut self, to: usize, select: bool) {
        if select {
            self.anchor.get_or_insert(self.cursor);
        } else {
            self.anchor = None;
        }
        self.cursor = to.min(self.chars.len());
    }

    fn word_left(&self, from: usize) -> usize {
        let mut i = from;
        while i > 0 && class(self.chars[i - 1]) == Class::Space {
            i -= 1;
        }
        if i > 0 {
            let c = class(self.chars[i - 1]);
            while i > 0 && class(self.chars[i - 1]) == c {
                i -= 1;
            }
        }
        i
    }

    fn word_right(&self, from: usize) -> usize {
        let n = self.chars.len();
        let mut i = from;
        while i < n && class(self.chars[i]) == Class::Space {
            i += 1;
        }
        if i < n {
            let c = class(self.chars[i]);
            while i < n && class(self.chars[i]) == c {
                i += 1;
            }
        }
        i
    }

    pub fn left(&mut self, word: bool, select: bool) {
        if !select {
            if let Some((a, _)) = self.selection() {
                self.anchor = None;
                self.cursor = a;
                return;
            }
        }
        let to = if word {
            self.word_left(self.cursor)
        } else {
            self.cursor.saturating_sub(1)
        };
        self.move_to(to, select);
    }

    pub fn right(&mut self, word: bool, select: bool) {
        if !select {
            if let Some((_, b)) = self.selection() {
                self.anchor = None;
                self.cursor = b;
                return;
            }
        }
        let to = if word {
            self.word_right(self.cursor)
        } else {
            self.cursor + 1
        };
        self.move_to(to, select);
    }

    pub fn home(&mut self, select: bool) {
        self.move_to(0, select);
    }

    pub fn end(&mut self, select: bool) {
        self.move_to(self.chars.len(), select);
    }

    /// Backspace: the selection, else a character or a word.
    pub fn backspace(&mut self, word: bool) {
        if self.delete_selection() {
            return;
        }
        let to = if word {
            self.word_left(self.cursor)
        } else {
            self.cursor.saturating_sub(1)
        };
        self.kill_range(to, self.cursor, word);
    }

    /// Delete: the selection, else a character or a word.
    pub fn delete(&mut self, word: bool) {
        if self.delete_selection() {
            return;
        }
        let to = if word {
            self.word_right(self.cursor)
        } else {
            (self.cursor + 1).min(self.chars.len())
        };
        self.kill_range(self.cursor, to, word);
    }

    fn kill_range(&mut self, a: usize, b: usize, remember: bool) {
        if a >= b {
            return;
        }
        let removed: String = self.chars.drain(a..b).collect();
        if remember {
            self.kill = removed;
        }
        self.cursor = a;
    }

    /// Ctrl-K.
    pub fn kill_to_end(&mut self) {
        self.kill_range(self.cursor, self.chars.len(), true);
    }

    /// Ctrl-U / Cmd-Backspace.
    pub fn kill_to_start(&mut self) {
        self.kill_range(0, self.cursor, true);
    }

    /// Ctrl-Y.
    pub fn yank(&mut self) {
        let text = self.kill.clone();
        self.insert_str(&text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ed(text: &str) -> Editor {
        let mut e = Editor::default();
        e.set(text);
        e
    }

    #[test]
    fn words_move_and_delete_like_a_text_field() {
        let mut e = ed("print %foo + *(i32*)%p");
        e.left(true, false);
        assert_eq!(e.before_cursor(), "print %foo + *(i32*)");
        e.left(true, false);
        assert_eq!(e.before_cursor(), "print %foo + *(i32");
        e.left(true, false);
        assert_eq!(e.before_cursor(), "print %foo + *(");
        e.home(false);
        e.right(true, false);
        assert_eq!(e.before_cursor(), "print");
        e.right(true, false);
        assert_eq!(e.before_cursor(), "print %foo");
        e.backspace(true);
        assert_eq!(e.text(), "print  + *(i32*)%p");
        e.end(false);
        e.backspace(true);
        assert_eq!(e.text(), "print  + *(i32*)");
        e.yank();
        assert_eq!(e.text(), "print  + *(i32*)%p");
    }

    #[test]
    fn selection_is_replaced_by_typing_and_collapses_on_arrows() {
        let mut e = ed("hello world");
        e.home(false);
        e.right(true, true);
        assert_eq!(e.selection(), Some((0, 5)));
        e.insert_str("bye");
        assert_eq!(e.text(), "bye world");
        e.select_all();
        e.backspace(false);
        assert!(e.is_empty());
        let mut e = ed("abc");
        e.left(false, true);
        e.left(false, false);
        assert_eq!(
            (e.cursor, e.selection()),
            (2, None),
            "an arrow without shift goes to the start of the selection"
        );
    }

    #[test]
    fn kill_and_delete_forward() {
        let mut e = ed("one two three");
        e.home(false);
        e.right(true, false);
        e.kill_to_end();
        assert_eq!(e.text(), "one");
        e.yank();
        assert_eq!(e.text(), "one two three");
        e.home(false);
        e.delete(true);
        assert_eq!(e.text(), " two three");
        e.kill_to_start();
        assert_eq!(e.text(), " two three");
    }
}
