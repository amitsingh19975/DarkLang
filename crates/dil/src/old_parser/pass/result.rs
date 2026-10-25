#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassResult {
    Success,
    /// Fatal — pipeline stops immediately.
    Failure,
}

impl PassResult {
    pub fn is_ok(self) -> bool {
        self == Self::Success
    }
    pub fn is_err(self) -> bool {
        self == Self::Failure
    }
}
