pub mod resolve_alias;
pub mod type_inference;
pub mod verify_returns;

pub use resolve_alias::ResolveAliasPass;
pub use type_inference::TypeInferencePass;
pub use verify_returns::VerifyReturnsPass;
