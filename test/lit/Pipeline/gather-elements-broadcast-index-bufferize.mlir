// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --canonicalize --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" --hip-promote-strided-operands --hip-use-output-allocator --split-input-file %s | FileCheck %s

// What this file tests: the hip.gather that replaces a hip.gather_elements
// with a broadcast index vector (lib/Dialect/Hip/IR/HipGatherElementsCanonicalize.cpp)
// through the buffer passes that follow it in buildOnnxToHipPipelineTail.
//
// The gather reads the index vector the broadcast read, collapsed to rank 1.
// That vector was never the operand of a HIP runtime call: it can be a strided
// view, which a HIP runtime call must not receive.

// The index vector is a column of a matrix: its 8 elements are 6 apart in
// memory. The gather gets a contiguous copy.
// CHECK-LABEL: func.func @strided_index_vector
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: memref<4x32x16xf32>, %[[M:[^:, ]+]]: memref<8x6xi64>
// CHECK-NOT:     hip.expand
// CHECK-NOT:     hip.gather_elements
// CHECK:         %[[VIEW:.*]] = memref.subview %[[M]][0, 3] [8, 1] [1, 1]
// CHECK:         %[[V:.*]] = memref.collapse_shape %[[VIEW]] {{\[\[}}0, 1]] : memref<8x1xi64, strided<[6, 1], offset: 3>> into memref<8xi64, strided<[6], offset: 3>>
// CHECK:         %[[COPY:.*]] = memref.alloc() : memref<8xi64>
// CHECK:         memref.copy %[[V]], %[[COPY]]
// CHECK:         hip.gather(%[[CTX]]) ins(%[[X]], %[[COPY]] : memref<4x32x16xf32>, memref<8xi64>) outs(%{{.*}} : memref<4x8x16xf32>) {axis = 1 : i64}
func.func @strided_index_vector(%ctx: !hip.context, %x: tensor<4x32x16xf32>, %m: tensor<8x6xi64>, %shape: tensor<3xi64>) -> tensor<4x8x16xf32> {
  %idx = tensor.extract_slice %m[0, 3] [8, 1] [1, 1] : tensor<8x6xi64> to tensor<8x1xi64>
  %e0 = tensor.empty() : tensor<4x8x16xi64>
  %i = hip.expand(%ctx) ins(%idx, %shape : tensor<8x1xi64>, tensor<3xi64>) outs(%e0 : tensor<4x8x16xi64>) : tensor<4x8x16xi64>
  %e1 = tensor.empty() : tensor<4x8x16xf32>
  %y = hip.gather_elements(%ctx) ins(%x, %i : tensor<4x32x16xf32>, tensor<4x8x16xi64>) outs(%e1 : tensor<4x8x16xf32>) {axis = 1 : i64} : tensor<4x8x16xf32>
  return %y : tensor<4x8x16xf32>
}
