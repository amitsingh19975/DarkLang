use dark_lang_common::{cpu::regs::RegView, define_index};

use crate::types::TypeDescriptor;

define_index!(AsmBlobIndex {});

pub(crate) struct AsmBlob {
    pub(crate) x86_64: Vec<u8>,
    pub(crate) arm64: Vec<u8>,
    pub(crate) riscv64: Vec<u8>,
    // wasm blob cannot be executed
    // pub(crate) wasm64: Vec<u8>,
    pub(crate) mapping: AsmMapping,
}

pub(crate) struct AsmMapping {
    pub(crate) args: Vec<(RegView, TypeDescriptor)>,
    pub(crate) ret: (RegView, TypeDescriptor),
}
