pub type IndexType = i32;

pub trait Index: std::fmt::Debug + PartialEq + Eq + Clone + Default {
    fn is_valid(&self) -> bool {
        self.value() >= 0
    }

    fn as_unsigned(&self) -> u32 {
        assert!(self.is_valid());
        return self.value() as u32;
    }

    fn value(&self) -> IndexType;

    fn from_raw(value: IndexType) -> Self;
}
