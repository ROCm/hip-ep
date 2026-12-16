// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --onnx-to-hip-pipeline --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s
// RUN: hip-mlir-opt %s --hip-rocmlir-fusion --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=ROCMLIR

// hip-decompose-pow runs after every pass that matches hip.pow exponents
// (LayerNorm folding in the head, GELU and batch-norm fusion) and before
// constants are externalized; the rocMLIR fusion starts with it.

// CHECK: hip-fold-layer-norm
// CHECK: hip-fusion-transform
// CHECK: hip-fold-batchnorm
// CHECK: hip-decompose-pow
// CHECK: hip-externalize-constants
// ROCMLIR: hip-decompose-pow
// ROCMLIR: hip-merge-sibling-matmuls
// ROCMLIR: hip-fuse-rocmlir-anchor

module {
  func.func @main_graph(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    return %arg0 : tensor<4x8xf32>
  }
}
