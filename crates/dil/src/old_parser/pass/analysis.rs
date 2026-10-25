use std::any::{Any, TypeId};

use ahash::AHashMap;

use super::{context::PassContext, op_ref::OpRef, preservation::AnalysisPreservation};

/// Trait for IR analyses that can be computed lazily and cached.
pub trait Analysis: Any + 'static + Sized {
    fn name() -> &'static str;
    fn compute(op: OpRef<'_>, am: &AnalysisManager, ctx: &PassContext) -> Self;
}

pub struct AnalysisManager {
    /// Module-level analysis cache: TypeId → boxed result.
    module_cache: AHashMap<TypeId, Box<dyn Any>>,
    /// Function-level analysis cache: (func ptr as usize, TypeId) → boxed result.
    function_cache: AHashMap<(usize, TypeId), Box<dyn Any>>,
}

impl AnalysisManager {
    pub fn new() -> Self {
        Self {
            module_cache: Default::default(),
            function_cache: Default::default(),
        }
    }

    /// Return a cached analysis, computing it on first access.
    pub fn get_analysis<A: Analysis>(&mut self, op: OpRef<'_>, ctx: &PassContext) -> &A {
        let type_key = TypeId::of::<A>();
        match op {
            OpRef::Module(_m) => {
                if !self.module_cache.contains_key(&type_key) {
                    let result = A::compute(op, self, ctx);
                    self.module_cache.insert(type_key, Box::new(result));
                }
                self.module_cache[&type_key]
                    .downcast_ref::<A>()
                    .expect("analysis downcast")
            }
            OpRef::Function(func, _) => {
                let func_key = (func as *const _ as usize, type_key);
                if !self.function_cache.contains_key(&func_key) {
                    let result = A::compute(op, self, ctx);
                    self.function_cache.insert(func_key, Box::new(result));
                }
                self.function_cache[&func_key]
                    .downcast_ref::<A>()
                    .expect("analysis downcast")
            }
            OpRef::Op(node, _) => {
                // Op-level analyses keyed by the op node for now.
                let func_key = (node as *const _ as usize, type_key);
                if !self.function_cache.contains_key(&func_key) {
                    let result = A::compute(op, self, ctx);
                    self.function_cache.insert(func_key, Box::new(result));
                }
                self.function_cache[&func_key]
                    .downcast_ref::<A>()
                    .expect("analysis downcast")
            }
        }
    }

    /// Invalidate all cached analyses not preserved by `preservation`.
    pub fn invalidate(&mut self, op: OpRef<'_>, preservation: &AnalysisPreservation) {
        match op {
            OpRef::Module(_) => {
                self.module_cache
                    .retain(|k, _| preservation.is_preserved_by_id(*k));
                self.function_cache
                    .retain(|(_, k), _| preservation.is_preserved_by_id(*k));
            }
            OpRef::Function(func, _) => {
                let func_ptr = func as *const _ as usize;
                self.function_cache
                    .retain(|(f, k), _| *f != func_ptr || preservation.is_preserved_by_id(*k));
            }
            OpRef::Op(node, _) => {
                let func_ptr = node as *const _ as usize;
                self.function_cache
                    .retain(|(f, k), _| *f != func_ptr || preservation.is_preserved_by_id(*k));
            }
        }
    }
}

impl Default for AnalysisManager {
    fn default() -> Self {
        Self::new()
    }
}
