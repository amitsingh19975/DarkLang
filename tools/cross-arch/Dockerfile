# A Linux build/test image for one architecture, run under Docker's qemu user-mode emulation when the platform is not the host's.
# LLVM=1 installs LLVM/MLIR 22 from apt.llvm.org (packaged for amd64, arm64, s390x only), so the JIT crate builds; LLVM=0 is VM-only.
# compiler-rt (libclang-rt) is there for the JIT: the routines a target's own runtime lacks (s390x's libgcc has no f16 conversions).
FROM rust:1-trixie
ARG LLVM=1
RUN apt-get update && apt-get install -y --no-install-recommends m4 make cmake pkg-config autoconf automake libtool \
        ca-certificates wget gnupg libzstd-dev zlib1g-dev libxml2-dev libedit-dev libncurses-dev \
    && rm -rf /var/lib/apt/lists/*
RUN if [ "$LLVM" = 1 ]; then \
        wget -qO /etc/apt/trusted.gpg.d/apt.llvm.org.asc https://apt.llvm.org/llvm-snapshot.gpg.key \
        && echo "deb http://apt.llvm.org/trixie/ llvm-toolchain-trixie-22 main" > /etc/apt/sources.list.d/llvm.list \
        && apt-get update \
        && apt-get install -y --no-install-recommends llvm-22-dev libmlir-22-dev mlir-22-tools libclang-22-dev clang-22 libpolly-22-dev \
        && (apt-get install -y --no-install-recommends libomp-22-dev || true) \
        && apt-get install -y --no-install-recommends libclang-rt-22-dev \
        && ln -sf llvm-config /usr/lib/llvm-22/bin/llvm-config-22 \
        && rm -rf /var/lib/apt/lists/*; \
    fi
ENV LLVM_SYS_221_PREFIX=/usr/lib/llvm-22 \
    MLIR_SYS_220_PREFIX=/usr/lib/llvm-22 \
    TABLEGEN_220_PREFIX=/usr/lib/llvm-22 \
    LIBCLANG_PATH=/usr/lib/llvm-22/lib \
    BINDGEN_EXTRA_CLANG_ARGS="" \
    PATH=/usr/lib/llvm-22/bin:$PATH \
    CARGO_TARGET_DIR=/target
WORKDIR /src
