// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --onnx-to-hip-pipeline --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s
// RUN: hip-mlir-opt %s --hip-rocmlir-fusion --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=ROCMLIR

// hip-normalize runs once, right after the frontend conversion and before
// every pass that matches hip ops (batch-norm and LayerNorm folding in the
// head, the fusions in the tail). The rocMLIR fusion runs after the head and
// does not repeat it.

// CHECK: convert-onnx-to-hip
// CHECK-NEXT: func.func(
// CHECK-NEXT: hip-normalize
// CHECK: hip-recognize-nearest-upsample
// CHECK: hip-fold-batchnorm
// CHECK: hip-fold-layer-norm
// CHECK: hip-fuse-reduce-of-product
// CHECK: hip-fusion-transform
// CHECK-NOT: hip-normalize
// ROCMLIR-NOT: hip-normalize

module {
  func.func @main_graph(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    return %arg0 : tensor<4x8xf32>
  }
}
