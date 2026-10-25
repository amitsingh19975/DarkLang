"""Download + extract Arm's A64 ISA XML (the Machine-Readable Spec).

Arm's own data — NOT LLVM. `developer.arm.com` CDN paths rotate per release and
redirect through a support portal, so the default URL points at a stable
Internet Archive mirror of the A-profile release. Override with the
`ISA_ARM_XML_URL` env var, or edit `DEFAULT_URL` to a newer Arm release.

Stdlib only (urllib + tarfile) — no third-party deps.
"""
from __future__ import annotations

import os
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

# A-profile A64 ISA XML. ~56 MB tarball; expands to per-instruction XML files.
DEFAULT_URL = (
    "https://archive.org/download/arm-xml-a-profile-2022-12/"
    "ISA_A64_xml_A_profile-2022-12.tar.gz"
)

_MARKER = ".extracted"          # sentinel written after a successful extract


def ensure_arm_xml(dest: Path, url: str | None = None, force: bool = False) -> Path:
    """Ensure `dest` holds the extracted instruction XML. Downloads + extracts
    only if missing (or `force`). Returns `dest`."""
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / _MARKER
    if marker.exists() and not force:
        return dest

    url = url or os.environ.get("ISA_ARM_XML_URL", DEFAULT_URL)
    print(f"fetch: downloading Arm A64 ISA XML\n       {url}", file=sys.stderr)

    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tarball = Path(tmp.name)
    try:
        _download(url, tarball)
        n = _extract_instruction_xml(tarball, dest)
        print(f"fetch: extracted {n} XML files -> {dest}", file=sys.stderr)
    finally:
        tarball.unlink(missing_ok=True)

    marker.write_text(url + "\n")
    return dest


def _download(url: str, out: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "isa_gen/1.0"})
    with urllib.request.urlopen(req) as resp, out.open("wb") as f:  # noqa: S310
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(1 << 16):
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = 100 * done // total
                print(f"\r       {done >> 20} / {total >> 20} MiB ({pct}%)",
                      end="", file=sys.stderr)
        print(file=sys.stderr)


def _extract_instruction_xml(tarball: Path, dest: Path) -> int:
    """Extract only regular `*.xml` members, flattened to basenames in `dest`.
    Path-traversal safe: ignores directory structure and any non-xml member."""
    count = 0
    with tarfile.open(tarball, "r:*") as tar:
        for member in tar.getmembers():
            if not member.isreg():
                continue
            name = Path(member.name).name  # strip any directory component
            if not name.endswith(".xml"):
                continue
            src = tar.extractfile(member)
            if src is None:
                continue
            (dest / name).write_bytes(src.read())
            count += 1
    return count
