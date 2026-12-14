use dark_lang_common::value_store::IdentifierId;
use smallvec::{SmallVec, smallvec};

use super::{
    ids::{AttrId, OpId, RegionId, TypeId},
    loc::TokenSpanIndex,
    op::Param,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Visibility {
    #[default]
    Public,
    Private,
    Nested,
}

/// Cached coroutine/suspension summary for a function, persisted in `.dilm` and `.dilb` metadata
/// so downstream compilations and root reachability do not need to re-scan function bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
#[repr(u8)]
pub enum SuspendKind {
    /// Purely synchronous: never reaches `coro.suspend`/`coro.yield` or a suspending indirect call.
    #[default]
    None = 0,
    /// Directly or transitively suspends (or calls a potentially-suspending indirect target).
    MaySuspend = 1,
    /// Effect-polymorphic in callback/generic parameters; suspends iff a caller-supplied callback does.
    Poly = 2,
    /// Stackless generator function (`coro.yield`), lowered into a `~Move` iterator state machine.
    Generator = 3,
}

impl SuspendKind {
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x3 {
            0 => Self::None,
            1 => Self::MaySuspend,
            2 => Self::Poly,
            _ => Self::Generator,
        }
    }

    #[inline]
    pub const fn bits(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn can_suspend(self) -> bool {
        !matches!(self, Self::None)
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
    pub struct FuncFlags: u32 {
        const GENERIC      = 1 << 0;
        const INLINE       = 1 << 1;
        const NORETURN     = 1 << 2;
        const VARIADIC     = 1 << 3;  // trailing `...`: accepts >= params.len() args
        const SUSPEND_MAY  = 1 << 4;  // directly or transitively may suspend (`coro.suspend`)
        const SUSPEND_POLY = 1 << 5;  // effect-polymorphic in callback/generic params
        const GENERATOR    = 1 << 6;  // stackless generator (`coro.yield`)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuncInfo {
    pub name: IdentifierId,
    pub name_span: TokenSpanIndex,
    pub params: SmallVec<[Param; 1]>,
    pub ret_ty: SmallVec<[(TypeId, TokenSpanIndex); 1]>,
    pub flags: FuncFlags,
    pub visibility: Visibility,
    pub attrs: AttrId,

    pub body: RegionId,
    pub parent: OpId,
}

impl FuncInfo {
    pub fn new_empty(name: IdentifierId, attrs: AttrId) -> Self {
        Self {
            name,
            name_span: TokenSpanIndex::INVALID,
            params: smallvec![],
            ret_ty: smallvec![],
            flags: FuncFlags::empty(),
            visibility: Visibility::default(),
            attrs,
            body: RegionId::INVALID,
            parent: OpId::INVALID,
        }
    }

    pub fn is_extern(&self) -> bool {
        return !self.body.is_valid();
    }

    pub fn is_generic(&self) -> bool {
        return self.flags.contains(FuncFlags::GENERIC);
    }

    pub fn is_inline(&self) -> bool {
        return self.flags.contains(FuncFlags::INLINE);
    }

    pub fn is_noreturn(&self) -> bool {
        return self.flags.contains(FuncFlags::NORETURN);
    }

    pub fn is_variadic(&self) -> bool {
        return self.flags.contains(FuncFlags::VARIADIC);
    }

    pub fn suspend_kind(&self) -> SuspendKind {
        if self.flags.contains(FuncFlags::GENERATOR) {
            SuspendKind::Generator
        } else if self.flags.contains(FuncFlags::SUSPEND_MAY) {
            SuspendKind::MaySuspend
        } else if self.flags.contains(FuncFlags::SUSPEND_POLY) {
            SuspendKind::Poly
        } else {
            SuspendKind::None
        }
    }
}
