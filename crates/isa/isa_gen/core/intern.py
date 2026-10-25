"""String / register interners for the blob packer."""
from __future__ import annotations

from .schema import ArchTable


class StringPool:
    """Deduplicating string interner -> StrId (u32).

    Emits two sections:
      - `blob`:    all unique UTF-8 bytes concatenated
      - `offsets`: [u32; n+1]; string i == blob[off[i]..off[i+1]]
    Empty string is always id 0.
    """

    def __init__(self) -> None:
        self._ids: dict[str, int] = {}
        self._strs: list[str] = []
        self.id("")  # reserve id 0 == ""

    def id(self, s: str) -> int:
        i = self._ids.get(s)
        if i is None:
            i = len(self._strs)
            self._ids[s] = i
            self._strs.append(s)
        return i

    def sections(self) -> tuple[bytes, list[int]]:
        blob = bytearray()
        offsets = [0]
        for s in self._strs:
            blob += s.encode("utf-8")
            offsets.append(len(blob))
        return bytes(blob), offsets

    def __len__(self) -> int:
        return len(self._strs)


class RegIdPool:
    """Maps physical register names -> RegId (u16), case-preserving (LLVM
    casing). Built eagerly from every register named anywhere in the table so
    ids are stable and dense.
    """

    def __init__(self, table: ArchTable) -> None:
        self._ids: dict[str, int] = {}
        self.names: list[str] = []
        # Deterministic order: reg-class declaration order, then implicit regs.
        for rc in table.reg_classes:
            for r in rc.regs:
                self._intern(r)
        for ins in table.instrs:
            for r in ins.implicit_defs:
                self._intern(r)
            for r in ins.implicit_uses:
                self._intern(r)

    def _intern(self, name: str) -> int:
        i = self._ids.get(name)
        if i is None:
            i = len(self.names)
            if i > 0xFFFF:
                raise ValueError("RegId overflow (>65535 registers)")
            self._ids[name] = i
            self.names.append(name)
        return i

    def id(self, name: str) -> int:
        return self._ids[name]

    def __len__(self) -> int:
        return len(self.names)
