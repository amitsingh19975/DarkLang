#!/usr/bin/env bash
# Build and test the VM (dark-lang-dil) and, where LLVM 22 is packaged, the JIT (dark-lang-mlir) on another architecture under qemu.
#   tools/cross-arch/run.sh <arch> [cargo test args...]
# arch: amd64 | arm64 | s390x (VM + JIT) ; riscv64 | ppc64le | 386 | arm/v7 (VM only)
# Build outputs live in a Docker volume per arch (dark-target-<arch>), the cargo registry in dark-cargo-<arch>.
set -euo pipefail
arch=${1:?arch}; shift || true
root=$(cd "$(dirname "$0")/../.." && pwd)
tag=${arch//\//-}
case "$arch" in amd64|arm64|s390x) llvm=1; crates=(-p dark-lang-dil -p dark-lang-mlir) ;; *) llvm=0; crates=(-p dark-lang-dil) ;; esac
docker build --platform "linux/$arch" --build-arg LLVM=$llvm -t "dark-cross:$tag" "$root/tools/cross-arch"
docker run --rm --platform "linux/$arch" \
    -v "$root:/src:ro" -v "dark-target-$tag:/target" -v "dark-cargo-$tag:/usr/local/cargo/registry" \
    -e CARGO_BUILD_JOBS="${JOBS:-6}" -e RUST_BACKTRACE=1 \
    "dark-cross:$tag" cargo test --locked "${crates[@]}" "$@"
