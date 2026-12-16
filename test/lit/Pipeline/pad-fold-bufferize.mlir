// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --canonicalize --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" --hip-promote-strided-operands --hip-use-output-allocator --split-input-file %s | FileCheck %s

// What this file tests: the fold of a hip.pad that pads nothing
// (lib/Dialect/Hip/IR/HipPadCanonicalize.cpp) through the buffer passes that follow
// it in buildOnnxToHipPipelineTail.
//
// The fold hands the consumer the Pad's input, which was never the result of
// a HIP op: it can be a strided view or a graph input. Those need the same
// treatment any other such value gets, a contiguous copy for a HIP runtime
// consumer and a runtime-owned buffer for a graph output.

// A forwarded view must not reach a HIP runtime consumer as a strided pointer.
// CHECK-LABEL: func.func @forward_strided_view
// CHECK-NOT:     hip.pad
// CHECK:         %[[VIEW:.*]] = memref.subview
// CHECK:         %[[COPY:.*]] = memref.alloc() : memref<1x4x2xf32>
// CHECK:         memref.copy %[[VIEW]], %[[COPY]]
// CHECK:         hip.sigmoid{{.*}}ins(%[[COPY]] : memref<1x4x2xf32>)
// CHECK-NOT:     hip.pad
func.func @forward_strided_view(%ctx: !hip.context, %x: tensor<1x4x6xf32>, %pads: tensor<6xi64>) -> tensor<1x4x2xf32> {
  %slice = tensor.extract_slice %x[0, 0, 2] [1, 4, 2] [1, 1, 1] : tensor<1x4x6xf32> to tensor<1x4x2xf32>
  %e0 = tensor.empty() : tensor<1x4x2xf32>
  %0 = hip.pad(%ctx) ins(%slice, %pads : tensor<1x4x2xf32>, tensor<6xi64>) outs(%e0 : tensor<1x4x2xf32>) {mode = "constant", static_lower_pads = array<i64: 0, 0, 0>} : tensor<1x4x2xf32>
  %e1 = tensor.empty() : tensor<1x4x2xf32>
  %out = hip.sigmoid(%ctx) ins(%0 : tensor<1x4x2xf32>) outs(%e1 : tensor<1x4x2xf32>) : tensor<1x4x2xf32>
  return %out : tensor<1x4x2xf32>
}

// -----

// A forwarded graph input still needs a runtime-owned output.
// CHECK-LABEL: func.func @forward_graph_input
// CHECK-SAME:    (%[[CTX:[^, :]+]]: !hip.context, %[[X:[^, :]+]]: memref<1x8x4x4xf32>, %{{.*}}: memref<8xi64>)
// CHECK-NOT:     hip.pad
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<1x8x4x4xf32>
// CHECK:         memref.copy %[[X]], %[[OUT]]
// CHECK:         return %[[OUT]]
func.func @forward_graph_input(%ctx: !hip.context, %x: tensor<1x8x4x4xf32>, %pads: tensor<8xi64>) -> tensor<1x8x4x4xf32> {
  %e0 = tensor.empty() : tensor<1x8x4x4xf32>
  %0 = hip.pad(%ctx) ins(%x, %pads : tensor<1x8x4x4xf32>, tensor<8xi64>) outs(%e0 : tensor<1x8x4x4xf32>) {mode = "constant", static_lower_pads = array<i64: 0, 0, 0, 0>} : tensor<1x8x4x4xf32>
  return %0 : tensor<1x8x4x4xf32>
}
