#!/usr/bin/env bash
##
## Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
## Licensed under the MIT License.
##
set -euo pipefail
workspace=$(dirname "$(cygpath -u "$GITHUB_WORKSPACE")")
SRC="$workspace/llvm-project"
git init "$SRC"
git -C "$SRC" fetch --depth 1 "$1" "$2"
git -C "$SRC" checkout --detach FETCH_HEAD
trap 'sccache --show-stats' EXIT
cmake -G Ninja -S "$SRC/llvm" -B "$workspace/build-llvm" \
  -DCMAKE_C_COMPILER_LAUNCHER=sccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=sccache \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_PROJECTS="clang;mlir;lld" \
  -DLLVM_TARGETS_TO_BUILD="X86;AMDGPU" \
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded \
  -DCMAKE_INSTALL_PREFIX="$workspace/llvm-install" \
  -DLLVM_ENABLE_RTTI=ON \
  -DLLVM_ENABLE_ZLIB=OFF \
  -DLLVM_ENABLE_ZSTD=OFF \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_BUILD_TOOLS=ON \
  -DLLVM_DISTRIBUTION_COMPONENTS="clang;clang-resource-headers;llvm-link;llvm-config;llvm-tblgen;mlir-tblgen;mlir-pdll;mlir-linalg-ods-yaml-gen;mlir-opt;FileCheck;not;count;split-file;llvm-headers;llvm-libraries;cmake-exports;mlir-headers;mlir-libraries;mlir-cmake-exports;lld-headers;lld-libraries;lld-cmake-exports;lld;mlir-translate;llc;opt" \
  -DLLVM_INSTALL_UTILS=ON
cmake --build "$workspace/build-llvm" --target install-distribution
prefix="$workspace/llvm-install"
targets=$("$prefix/bin/llvm-config.exe" --targets-built)
grep -w X86 <<< "$targets"
grep -w AMDGPU <<< "$targets"
for tool in mlir-translate llc opt; do "$prefix/bin/$tool.exe" --version; done
