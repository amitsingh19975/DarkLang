bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
    pub struct OpFlags: u32 {
        /// Safe to erase when unused. Missing this flag means "assume effects".
        const PURE                = 1 << 0;
        /// Swapping source operands preserves the result.
        const COMMUTATIVE         = 1 << 1;

        /// Must be the final operation in its block.
        const TERMINATOR          = 1 << 2;
        /// Transfers control to another block.
        const BRANCH              = 1 << 3;
        /// Returns control to a function caller.
        const RETURN              = 1 << 4;
        /// Returns values to the enclosing operation.
        const YIELD               = 1 << 5;
        /// Invokes another callable value.
        const CALL                = 1 << 6;
        /// Control never continues to the following operation.
        const NORETURN            = 1 << 7;

        /// May read memory. A non-volatile load can also be `PURE`: the read
        /// constrains motion, while `PURE` says an unused result may be erased.
        const MAY_LOAD            = 1 << 8;
        /// May modify memory.
        const MAY_STORE           = 1 << 9;
        /// Implicitly modifies a machine condition register such as NZCV or
        /// EFLAGS, even when its explicit SSA results are unused.
        const WRITES_FLAGS        = 1 << 10;
        /// May trap for some inputs, but does not necessarily terminate every
        /// execution path (division, checked access, `ctrl.assert`, and so on).
        const MAY_TRAP            = 1 << 11;
        /// May update the floating-point exception state.
        const MAY_RAISE_FP_EXC    = 1 << 12;
        /// Accepts a variable number of operands.
        const VARIADIC            = 1 << 13;
        /// Branch target is computed at runtime rather than named statically.
        const INDIRECT_BRANCH     = 1 << 14;

        /// Enclosing SSA values are not implicitly visible in child regions.
        const ISOLATED_FROM_ABOVE = 1 << 15;
        /// Owns a scope containing named symbols.
        const SYMBOL_TABLE        = 1 << 16;
        /// Is addressable by `Op::sym_name` within a symbol table.
        const SYMBOL              = 1 << 17;

        /// Does the op produces constant value
        const IS_CONST            = 1 << 18;
    }
}

impl OpFlags {
    pub const OBSERVABLE_EFFECTS: Self = Self::MAY_STORE
        .union(Self::WRITES_FLAGS)
        .union(Self::MAY_TRAP)
        .union(Self::MAY_RAISE_FP_EXC)
        .union(Self::CALL)
        .union(Self::TERMINATOR)
        .union(Self::NORETURN);

    pub fn has_side_effects(self) -> bool {
        !self.contains(Self::PURE) || self.intersects(Self::OBSERVABLE_EFFECTS)
    }

    pub fn may_access_memory(self) -> bool {
        self.intersects(Self::MAY_LOAD | Self::MAY_STORE)
    }
}

impl std::fmt::Display for OpFlags {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return f.write_str("none");
        }

        const NAMES: &[(OpFlags, &str)] = &[
            (OpFlags::PURE, "pure"),
            (OpFlags::COMMUTATIVE, "commutative"),
            (OpFlags::TERMINATOR, "terminator"),
            (OpFlags::BRANCH, "branch"),
            (OpFlags::RETURN, "return"),
            (OpFlags::YIELD, "yield"),
            (OpFlags::CALL, "call"),
            (OpFlags::NORETURN, "noreturn"),
            (OpFlags::MAY_LOAD, "may_load"),
            (OpFlags::MAY_STORE, "may_store"),
            (OpFlags::WRITES_FLAGS, "writes_flags"),
            (OpFlags::MAY_TRAP, "may_trap"),
            (OpFlags::MAY_RAISE_FP_EXC, "may_raise_fp_exc"),
            (OpFlags::VARIADIC, "variadic"),
            (OpFlags::INDIRECT_BRANCH, "indirect_branch"),
            (OpFlags::ISOLATED_FROM_ABOVE, "isolated_from_above"),
            (OpFlags::SYMBOL_TABLE, "symbol_table"),
            (OpFlags::SYMBOL, "symbol"),
        ];

        let mut separator = "";
        for &(flag, name) in NAMES {
            if self.contains(flag) {
                f.write_str(separator)?;
                f.write_str(name)?;
                separator = " | ";
            }
        }
        Ok(())
    }
}
