//! The byte primitives of the format: LEB128 integers, length-prefixed strings.

use super::DilmError;

#[derive(Default)]
pub(super) struct Writer {
    pub(super) bytes: Vec<u8>,
}

impl Writer {
    pub(super) fn u8(&mut self, v: u8) {
        self.bytes.push(v);
    }

    pub(super) fn u32_le(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn u128_le(&mut self, v: u128) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn var(&mut self, mut v: u64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.bytes.push(byte);
                return;
            }
            self.bytes.push(byte | 0x80);
        }
    }

    pub(super) fn len(&mut self, n: usize) {
        self.var(n as u64);
    }

    pub(super) fn str(&mut self, s: &str) {
        self.len(s.len());
        self.bytes.extend_from_slice(s.as_bytes());
    }

    pub(super) fn raw(&mut self, bytes: &[u8]) {
        self.len(bytes.len());
        self.bytes.extend_from_slice(bytes);
    }

    pub(super) fn append(&mut self, other: &Writer) {
        self.bytes.extend_from_slice(&other.bytes);
    }
}

pub(super) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    /// How many bytes were read.
    pub(super) fn consumed(&self) -> usize {
        self.pos
    }

    pub(super) fn at_end(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], DilmError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or(DilmError::Truncated)?;
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    pub(super) fn u8(&mut self) -> Result<u8, DilmError> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn u32_le(&mut self) -> Result<u32, DilmError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("four bytes")))
    }

    pub(super) fn u128_le(&mut self) -> Result<u128, DilmError> {
        Ok(u128::from_le_bytes(self.take(16)?.try_into().expect("sixteen bytes")))
    }

    pub(super) fn var(&mut self) -> Result<u64, DilmError> {
        let mut out = 0u64;
        for shift in (0..70).step_by(7) {
            let byte = self.u8()?;
            out |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(out);
            }
        }
        Err(DilmError::Corrupt("an integer is too long".into()))
    }

    pub(super) fn index(&mut self) -> Result<usize, DilmError> {
        usize::try_from(self.var()?).map_err(|_| DilmError::Corrupt("an index does not fit".into()))
    }

    /// A count that has that many items after it (each at least one byte), so a corrupt file cannot ask for more than it holds.
    pub(super) fn count(&mut self) -> Result<usize, DilmError> {
        let n = self.index()?;
        if n > self.buf.len() - self.pos.min(self.buf.len()) + 1 {
            return Err(DilmError::Corrupt("a count is larger than the file".into()));
        }
        Ok(n)
    }

    pub(super) fn str(&mut self) -> Result<&'a str, DilmError> {
        let n = self.index()?;
        std::str::from_utf8(self.take(n)?).map_err(|_| DilmError::Corrupt("a string is not UTF-8".into()))
    }

    pub(super) fn raw(&mut self) -> Result<&'a [u8], DilmError> {
        let n = self.index()?;
        self.take(n)
    }
}
