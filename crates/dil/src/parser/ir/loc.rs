use dark_lang_common::value_store::IdentifierId;

#[derive(Debug, Clone, Copy)]
pub struct IrLoc {
    pub file: IdentifierId,
    pub offset: u32,
    pub len: u32,
}
