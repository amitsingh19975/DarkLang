#!/usr/bin/env bash
# Offline ISA-data generator. Produces committed, distilled+gzipped tblgen JSON.
#
# NEEDS AN LLVM *SOURCE* CHECKOUT — the per-target `.td` files
# (llvm/lib/Target/<Arch>/*.td). A Homebrew/binary LLVM install does NOT ship
# these; only `llvm-tblgen` + generic includes. Get them with:
#
#   git clone --depth 1 --branch llvmorg-<VER> \
#     --filter=blob:none --sparse https://github.com/llvm/llvm-project
#   cd llvm-project && git sparse-checkout set llvm/lib/Target llvm/include
#   export LLVM_SRC=$PWD
#
# This is run ONCE per LLVM bump by whoever updates the ISA data — never by the
# project build. Commit the output; the build only reads the committed JSON.
set -euo pipefail

: "${LLVM_SRC:?set LLVM_SRC to an llvm-project source checkout}"
TBLGEN="${LLVM_TBLGEN:-$(command -v llvm-tblgen || echo /opt/homebrew/opt/llvm/bin/llvm-tblgen)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../sources/tblgen"
mkdir -p "$OUT"

gen() {  # <arch-key> <target-subdir> <top-td>
  local arch=$1 dir=$2 td=$3
  echo "generating $arch from $dir/$td ..."
  "$TBLGEN" -dump-json \
    -I "$LLVM_SRC/llvm/lib/Target/$dir" \
    -I "$LLVM_SRC/llvm/include" \
    "$LLVM_SRC/llvm/lib/Target/$dir/$td" \
    | python3 "$HERE/distill.py" \
    | gzip -9 > "$OUT/$arch.json.gz"
  echo "  wrote $OUT/$arch.json.gz ($(du -h "$OUT/$arch.json.gz" | cut -f1))"
}

gen aarch64 AArch64 AArch64.td
gen x86_64  X86     X86.td
gen riscv64 RISCV   RISCV.td
gen powerpc PowerPC PPC.td
gen mips    Mips    Mips.td
gen sparc     Sparc     Sparc.td
gen systemz   SystemZ   SystemZ.td
gen avr       AVR       AVR.td
gen msp430    MSP430    MSP430.td
gen lanai     Lanai     Lanai.td
gen xcore     XCore     XCore.td
gen ve        VE        VE.td
gen loongarch LoongArch LoongArch.td
gen arm       ARM       ARM.td
gen ptx       NVPTX     NVPTX.td
gen amdgcn    AMDGPU    AMDGPU.td   # ~24 MB of JSON: not committed, only out/amdgcn.isa.blob.zz is
gen wasm      WebAssembly WebAssembly.td
