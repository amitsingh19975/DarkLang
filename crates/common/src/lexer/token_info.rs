use std::fmt::Display;

use crate::{
    index::Index,
    value_store::{IdentifierId, IntId, RealId},
};

use super::token_buffer::{TokenIndex, TokenKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenInfo<K> {
    pub kind: K,
    pub has_leading_space: bool,
    /// A line ended between the previous token and this one. A line end is also a space, so `has_leading_space` is
    /// set too.
    pub has_newline_before: bool,
    pub offset: u32,
    pub payload: i32,
}

impl<K> TokenInfo<K> {
    pub fn has_leading_space(&self) -> bool {
        self.has_leading_space
    }

    pub fn has_newline_before(&self) -> bool {
        self.has_newline_before
    }

    pub fn identifier_id(&self) -> IdentifierId {
        IdentifierId::new(self.payload)
    }

    pub fn set_identifier_id(&mut self, id: IdentifierId) {
        self.payload = id.value();
    }

    pub fn char_literal(&self) -> CharLiteralValue {
        CharLiteralValue {
            value: self.payload,
        }
    }

    pub fn set_char_literal(&mut self, c: CharLiteralValue) {
        self.payload = c.value as u32 as i32
    }

    pub fn int_id(&self) -> IntId {
        IntId::new(self.payload)
    }

    pub fn real_id(&self) -> RealId {
        RealId::new(self.payload)
    }

    pub fn offset(&self) -> u32 {
        self.offset
    }
}

impl<K: Copy + TokenKind> TokenInfo<K> {
    pub fn kind(&self) -> K {
        self.kind
    }
}

impl<K: TokenKind> TokenInfo<K> {
    pub fn integer_width(&self) -> (u16, u16) {
        debug_assert!(
            self.kind.is_integer_type()
                || self.kind.is_unsigned_integer_type()
                || self.kind.is_float_type()
                || self.kind.is_bfloat_type()
                || self.kind.is_bool_type()
                || self.kind.is_char_type()
        );
        // [upper][lower]
        // [simd_w][int_w]
        (
            (self.payload & 0xFFFF) as u16,
            ((self.payload >> 16) & 0xFFFF) as u16,
        )
    }

    pub fn closing_token_index(&self) -> TokenIndex {
        debug_assert!(self.kind.is_opening_symbol());
        TokenIndex::new(self.payload)
    }

    pub fn set_closing_token_index(&mut self, index: TokenIndex) {
        debug_assert!(self.kind.is_opening_symbol(), "{}", self.kind);
        self.payload = index.value();
    }

    pub fn opening_token_index(&self) -> TokenIndex {
        debug_assert!(self.kind.is_closing_symbol());
        TokenIndex::new(self.payload)
    }

    pub fn set_opening_token_index(&mut self, index: TokenIndex) {
        debug_assert!(self.kind.is_closing_symbol());
        self.payload = index.value();
    }

    pub fn error_length(&self) -> i32 {
        debug_assert!(self.kind.is_error());
        self.payload
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CharLiteralValue {
    pub value: i32,
}

impl From<char> for CharLiteralValue {
    fn from(value: char) -> Self {
        Self {
            value: value as i32,
        }
    }
}

impl From<CharLiteralValue> for char {
    fn from(value: CharLiteralValue) -> Self {
        unsafe { char::from_u32_unchecked(value.value as u32) }
    }
}

impl Display for CharLiteralValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", char::from(*self))
    }
}

pub fn pack_u16_into_u32(lower: u16, upper: u16) -> u32 {
    let lower_bits = lower as u32; // Occupies 0x0000XXXX
    let upper_bits = (upper as u32) << 16; // Occupies 0xXXXX0000

    upper_bits | lower_bits
}
