"""ArchPlugin ABC. Each in-tree arch subclasses this; the driver discovers
subclasses automatically (no registry file).

Tables come from two kinds of source, both LLVM-free:
  - hand-authored Python (`_aarch64_instrs.py`, and any arch without a spec);
  - Arm's official A64 ISA XML (the Machine-Readable Spec), parsed into the same
    `ArchTable`. Arm XML is NOT LLVM — it is Arm's own data.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from core.schema import ArchTable

SOURCES = Path(__file__).resolve().parent.parent / "sources"


class BuildCtx:
    """Services handed to `build()`. Keeps filesystem access out of plugins."""

    def source_dir(self, name: str) -> Path | None:
        """Return `sources/<name>` if it exists and is non-empty, else None so
        the plugin can fall back to a hand-authored table."""
        p = SOURCES / name
        if p.is_dir() and any(p.iterdir()):
            return p
        return None


class ArchPlugin(ABC):
    name: str = ""       # blob key / filename stem, e.g. "aarch64"
    triple: str = ""     # e.g. "aarch64-unknown-linux-gnu"

    @abstractmethod
    def build(self, ctx: BuildCtx) -> ArchTable:
        """Construct and return the normalized `ArchTable`."""
        raise NotImplementedError

    def refine(self, table: ArchTable) -> None:
        """Optional post-build fixups (constrain operand reg_classes, add
        synthetic classes). Runs after `build()`, before verify+pack. Default
        no-op."""
        return
