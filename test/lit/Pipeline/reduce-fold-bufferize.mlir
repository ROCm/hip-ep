// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --canonicalize --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" --hip-promote-strided-operands --hip-use-output-allocator --split-input-file %s | FileCheck %s

// What this file tests: the fold of a reduction over single elements
// (lib/Dialect/Hip/IR/HipReduceCanonicalize.cpp) through the buffer passes that
// follow it in buildOnnxToHipPipelineTail.
//
// The fold hands the consumer the reduction's input or a collapse of it, which
// was never the result of a HIP op: it can be a strided view or a graph input.
// Those need the same treatment any other such value gets, a contiguous copy
// for a HIP runtime consumer and a runtime-owned buffer for a graph output.

// A forwarded view must not reach a HIP runtime consumer as a strided pointer.
// CHECK-LABEL: func.func @forward_strided_view
// CHECK-NOT:     hip.reduce_sum
// CHECK:         %[[VIEW:.*]] = memref.subview
// CHECK:         %[[COPY:.*]] = memref.alloc() : memref<1x4x1xf32>
// CHECK:         memref.copy %[[VIEW]], %[[COPY]]
// CHECK:         hip.sigmoid{{.*}}ins(%[[COPY]] : memref<1x4x1xf32>)
// CHECK-NOT:     hip.reduce_sum
func.func @forward_strided_view(%ctx: !hip.context, %x: tensor<1x4x6xf32>, %axes: tensor<1xi64>) -> tensor<1x4x1xf32> {
  %slice = tensor.extract_slice %x[0, 0, 2] [1, 4, 1] [1, 1, 1] : tensor<1x4x6xf32> to tensor<1x4x1xf32>
  %e0 = tensor.empty() : tensor<1x4x1xf32>
  %0 = hip.reduce_sum(%ctx) ins(%slice, %axes : tensor<1x4x1xf32>, tensor<1xi64>) outs(%e0 : tensor<1x4x1xf32>) {reduced_axes = array<i64: 2>} : tensor<1x4x1xf32>
  %e1 = tensor.empty() : tensor<1x4x1xf32>
  %out = hip.sigmoid(%ctx) ins(%0 : tensor<1x4x1xf32>) outs(%e1 : tensor<1x4x1xf32>) : tensor<1x4x1xf32>
  return %out : tensor<1x4x1xf32>
}

// -----

// A collapsed graph input still needs a runtime-owned output.
// CHECK-LABEL: func.func @collapse_graph_input
// CHECK-SAME:    (%[[CTX:[^, :]+]]: !hip.context, %[[X:[^, :]+]]: memref<2x8x1x1xf32>, %{{.*}}: memref<2xi64>)
// CHECK-NOT:     hip.reduce_mean
// CHECK:         %[[VIEW:.*]] = memref.collapse_shape %[[X]]
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<2x8xf32>
// CHECK:         memref.copy %[[VIEW]], %[[OUT]]
// CHECK:         return %[[OUT]]
func.func @collapse_graph_input(%ctx: !hip.context, %x: tensor<2x8x1x1xf32>, %axes: tensor<2xi64>) -> tensor<2x8xf32> {
  %e0 = tensor.empty() : tensor<2x8xf32>
  %0 = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<2x8x1x1xf32>, tensor<2xi64>) outs(%e0 : tensor<2x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 2, 3>} : tensor<2x8xf32>
  return %0 : tensor<2x8xf32>
}
