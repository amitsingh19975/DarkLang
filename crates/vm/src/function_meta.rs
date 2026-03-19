use dark_lang_common::value_store::StringId;

use crate::{ids::FunctionId, module::Module};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FunctionMetaData {
    pub self_id: FunctionId,
    pub name: StringId,
    pub pure: bool,
}

impl FunctionMetaData {
    pub fn new_with_name(id: FunctionId, name: impl Into<String>, module: &mut Module) -> Self {
        let name = module.strings.add(name);
        Self {
            self_id: id,
            name,
            pure: false,
        }
    }

    pub fn set_pure(&mut self, f: bool) {
        self.pure = f;
    }
}
