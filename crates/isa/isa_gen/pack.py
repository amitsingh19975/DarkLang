#!/usr/bin/env python3
"""isa_gen CLI — generate ISA blobs from hand-authored Python arch tables.

  python pack.py                    build all arches -> out/
  python pack.py --only aarch64     build one arch
  python pack.py --fetch aarch64    download Arm A64 ISA XML into sources/
  python pack.py --emit-rust        regen ../src/isa/isa_gen.rs
  python pack.py --verify           CI: committed blobs match a fresh build
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make `core` and `arches` importable regardless of CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import driver, emit_rust  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="ISA blob generator")
    ap.add_argument("--only", metavar="ARCH", help="build a single arch")
    ap.add_argument("--fetch", metavar="ARCH", nargs="?", const="aarch64",
                    help="download source spec for ARCH (default aarch64)")
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    ap.add_argument("--emit-rust", action="store_true", help="regen isa_gen.rs")
    ap.add_argument("--verify", action="store_true", help="check committed blobs")
    args = ap.parse_args()

    if args.fetch:
        _fetch(args.fetch, args.force)
        return 0

    if args.emit_rust:
        emit_rust.emit()
        return 0

    if args.verify:
        return driver.verify_committed(args.only)

    driver.run(args.only)
    return 0


def _fetch(arch: str, force: bool) -> None:
    from core.fetch import ensure_arm_xml
    from arches.base import SOURCES

    if arch != "aarch64":
        raise SystemExit(f"no downloadable source for {arch!r} (hand-author it)")
    ensure_arm_xml(SOURCES / "aarch64-xml", force=force)


if __name__ == "__main__":
    raise SystemExit(main())
