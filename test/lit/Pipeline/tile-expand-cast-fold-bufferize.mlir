// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --canonicalize --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" --hip-promote-strided-operands --hip-use-output-allocator --split-input-file %s | FileCheck %s

// What this file tests: the folds of a hip.expand that broadcasts nothing
// (lib/Dialect/Hip/IR/HipTileExpandCanonicalize.cpp) and of a hip.cast to the
// input's own type (lib/Dialect/Hip/IR/HipCastCanonicalize.cpp) through the buffer
// passes that follow them in buildOnnxToHipPipelineTail.
//
// A fold hands the consumer the op's input, which was never the result of a
// HIP op: it can be a strided view or a graph input. Those need the same
// treatment any other such value gets, a contiguous copy for a HIP runtime
// consumer and a runtime-owned buffer for a graph output.

// A forwarded view must not reach a HIP runtime consumer as a strided pointer.
// CHECK-LABEL: func.func @forward_strided_view
// CHECK-NOT:     hip.expand
// CHECK:         %[[VIEW:.*]] = memref.subview
// CHECK:         %[[COPY:.*]] = memref.alloc() : memref<1x4x2xf32>
// CHECK:         memref.copy %[[VIEW]], %[[COPY]]
// CHECK:         hip.sigmoid{{.*}}ins(%[[COPY]] : memref<1x4x2xf32>)
// CHECK-NOT:     hip.expand
func.func @forward_strided_view(%ctx: !hip.context, %x: tensor<1x4x6xf32>, %shape: tensor<3xi64>) -> tensor<1x4x2xf32> {
  %slice = tensor.extract_slice %x[0, 0, 2] [1, 4, 2] [1, 1, 1] : tensor<1x4x6xf32> to tensor<1x4x2xf32>
  %e0 = tensor.empty() : tensor<1x4x2xf32>
  %0 = hip.expand(%ctx) ins(%slice, %shape : tensor<1x4x2xf32>, tensor<3xi64>) outs(%e0 : tensor<1x4x2xf32>) : tensor<1x4x2xf32>
  %e1 = tensor.empty() : tensor<1x4x2xf32>
  %out = hip.sigmoid(%ctx) ins(%0 : tensor<1x4x2xf32>) outs(%e1 : tensor<1x4x2xf32>) : tensor<1x4x2xf32>
  return %out : tensor<1x4x2xf32>
}

// -----

// A forwarded graph input still needs a runtime-owned output.
// CHECK-LABEL: func.func @forward_graph_input
// CHECK-SAME:    (%[[CTX:[^, :]+]]: !hip.context, %[[X:[^, :]+]]: memref<2x3xf32>)
// CHECK-NOT:     hip.cast
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<2x3xf32>
// CHECK:         memref.copy %[[X]], %[[OUT]]
// CHECK:         return %[[OUT]]
func.func @forward_graph_input(%ctx: !hip.context, %x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %e0 = tensor.empty() : tensor<2x3xf32>
  %0 = hip.cast(%ctx) ins(%x : tensor<2x3xf32>) outs(%e0 : tensor<2x3xf32>) {to = 1 : i64} : tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
