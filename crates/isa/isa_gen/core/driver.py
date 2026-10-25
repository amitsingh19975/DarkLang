"""Plugin discovery + build/verify/pack/write orchestration."""
from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from . import blob, verify
from .schema import ArchTable

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "out"


def _load_all_plugins() -> list:
    """Import every module under `arches/` so ArchPlugin subclasses register,
    then instantiate each concrete subclass."""
    import arches
    from arches.base import ArchPlugin

    for mod in pkgutil.iter_modules(arches.__path__):
        if mod.name.startswith("_") or mod.name == "base":
            continue
        importlib.import_module(f"arches.{mod.name}")

    return [cls() for cls in _all_subclasses(ArchPlugin) if getattr(cls, "name", "")]


def _all_subclasses(cls) -> list:
    out = []
    for sub in cls.__subclasses__():
        out.append(sub)
        out.extend(_all_subclasses(sub))
    return out


def build_table(name: str | None = None) -> list[tuple[str, ArchTable]]:
    from arches.base import BuildCtx

    ctx = BuildCtx()
    tables = []
    for plugin in _load_all_plugins():
        if name and plugin.name != name:
            continue
        table = plugin.build(ctx)
        plugin.refine(table)  # per-position constraints / synthetic classes
        tables.append((plugin.name, table))
    if name and not tables:
        raise SystemExit(f"no plugin named {name!r}")
    return tables


import zlib

# Committed artifact is zlib-compressed (~16% of raw). The Rust loader inflates
# once at startup via miniz_oxide (`Isa::from_zlib`).
BLOB_EXT = ".isa.blob.zz"


def run(name: str | None = None, out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for arch, table in build_table(name):
        verify.check(table)
        data = blob.pack(table)
        comp = zlib.compress(data, 9)
        path = out_dir / f"{arch}{BLOB_EXT}"
        _write_atomic(path, comp)
        print(
            f"{arch:10s} {len(table.instrs):6d} instrs "
            f"{len(table.reg_classes):4d} regclasses "
            f"{len(data) // 1024:5d}KB -> {len(comp) // 1024:4d}KB "
            f"({100 * len(comp) // len(data)}%)  {path.name}"
        )


def verify_committed(name: str | None = None, out_dir: Path = OUT_DIR) -> int:
    """CI guard: committed blob must match a fresh build. Returns exit code."""
    rc = 0
    for arch, table in build_table(name):
        verify.check(table)
        fresh = zlib.compress(blob.pack(table), 9)
        path = out_dir / f"{arch}{BLOB_EXT}"
        if not path.exists():
            print(f"MISSING {path}")
            rc = 1
        elif path.read_bytes() != fresh:
            print(f"STALE   {path} (rerun `python pack.py --only {arch}`)")
            rc = 1
        else:
            print(f"OK      {path}")
    return rc


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
