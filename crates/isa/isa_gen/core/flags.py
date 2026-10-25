"""Canonical instruction-flag ABI.

THE single source of truth for flag bit positions. Both the blob (written here)
and the Rust `McInstrFlags` consts (generated via `emit_rust.py`) derive from
this dict, so they cannot drift.

Bit numbers intentionally match the historical `McInstrFlags` layout so existing
Rust that references these constants keeps working. Bits 8 and 9 (formerly
IS_PSEUDO / IS_META) are RESERVED and never set: pseudo/meta instructions are
filtered out at generation time, so no flag is needed to mark them.
"""

# name -> bit position. RESERVED gaps (8, 9) are omitted deliberately.
FLAGS: dict[str, int] = {
    "MAY_LOAD": 0,
    "MAY_STORE": 1,
    "IS_CALL": 2,
    "IS_BRANCH": 3,
    "IS_RETURN": 4,
    "IS_TERM": 5,
    "UNMODELED": 6,   # hasUnmodeledSideEffects
    "IS_BARRIER": 7,
    # 8, 9 reserved (were IS_PSEUDO / IS_META) — see module docstring.
    "IS_COMPARE": 10,
    "IS_TRAP": 11,
    "MAY_RAISE_FP_EXC": 12,
    "IS_CONVERGENT": 13,
    "IS_INDIRECT_BR": 14,
    "HAS_OPT_DEF": 15,
    "HAS_DELAY_SLOT": 16,
    "IS_COMMUTABLE": 17,
    "IS_MOVE_IMM": 18,
    "IS_AUTHENTICATED": 19,
}

RESERVED_BITS = (8, 9)


def bit(name: str) -> int:
    """Mask for a single flag."""
    return 1 << FLAGS[name]


# The subset that constitutes an observable side effect (mirrors
# `McInstrFlags::has_side_effects` on the Rust side). Used to derive UNMODELED.
_MODELED_SIDE_EFFECTS = (
    "MAY_LOAD",
    "MAY_STORE",
    "IS_CALL",
    "IS_TRAP",
    "IS_COMPARE",
    "MAY_RAISE_FP_EXC",
    "IS_CONVERGENT",
)


def any_modeled(flagset: int) -> bool:
    """True if `flagset` already carries a modeled side effect."""
    mask = 0
    for n in _MODELED_SIDE_EFFECTS:
        mask |= bit(n)
    return flagset & mask != 0
