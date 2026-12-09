// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-push-transpose-through-pointwise moves a transpose below the pointwise
// ops that read it, when their other operands are constants, scalars or
// transposes with the same permutation. The op then runs on the transpose's
// input layout, and one transpose of its result serves all of its uses.
//
// 1. An add of a transpose and a constant: the add runs on the input layout,
//    the constant is permuted, and a transpose is rebuilt after the add. The
//    original transpose stays for its other reader.
// 2. A function argument is not a constant: stays.
// 3. The transpose reads a matmul result: stays (the anchor planning owns it).
// 4. Two uses of the add's result: they share one transpose.
// ============================================================================

// RUN: hip-mlir-opt --split-input-file --hip-push-transpose-through-pointwise %s \
// RUN:   | FileCheck %s

// The constant is the transposed one. Element [0][j][i] of the new constant is
// element [0][i][j] of the old one, so [1 2; 3 4; 5 6] becomes [1 3 5; 2 4 6].
// The new constant is a fresh carrier: it must not repeat the old one's
// serialization_order or source_name, so its attribute list is only `value`.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%{{.*}} : tensor<1x2x3xf32>)
// CHECK: hip.constant {value = dense<{{\[\[\[}}1.000000e+00, 3.000000e+00, 5.000000e+00], [2.000000e+00, 4.000000e+00, 6.000000e+00]]]> : tensor<1x2x3xf32>} : tensor<1x2x3xf32>
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins({{.*}} : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
// CHECK: %[[O:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<1x2x3xf32>)
// CHECK: return %[[T]], %[[O]]
func.func @main_graph(%ctx: !hip.context, %r: tensor<1x2x3xf32>)
    -> (tensor<1x3x2xf32>, tensor<1x3x2xf32>) {
  %te = tensor.empty() : tensor<1x3x2xf32>
  %t = hip.transpose(%ctx) ins(%r : tensor<1x2x3xf32>)
      outs(%te : tensor<1x3x2xf32>) {perm = [0, 2, 1]} : tensor<1x3x2xf32>
  %c = hip.constant {serialization_order = 7 : i64, source_name = "bias", value = dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]> : tensor<1x3x2xf32>} : tensor<1x3x2xf32>
  %ae = tensor.empty() : tensor<1x3x2xf32>
  %a = hip.add(%ctx) ins(%t, %c : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
      outs(%ae : tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
  return %t, %a : tensor<1x3x2xf32>, tensor<1x3x2xf32>
}

// -----

// A function argument is not a constant, so the add keeps its layout.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%{{.*}} : tensor<1x2x3xf32>)
// CHECK: hip.add({{.*}}) ins(%[[T]], %{{.*}} : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
func.func @main_graph(%ctx: !hip.context, %r: tensor<1x2x3xf32>,
                      %c: tensor<1x3x2xf32>) -> tensor<1x3x2xf32> {
  %te = tensor.empty() : tensor<1x3x2xf32>
  %t = hip.transpose(%ctx) ins(%r : tensor<1x2x3xf32>)
      outs(%te : tensor<1x3x2xf32>) {perm = [0, 2, 1]} : tensor<1x3x2xf32>
  %ae = tensor.empty() : tensor<1x3x2xf32>
  %a = hip.add(%ctx) ins(%t, %c : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
      outs(%ae : tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
  return %a : tensor<1x3x2xf32>
}

// -----

// The transpose reads a matmul result, so the anchor planning decides where
// it goes.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[M:.*]] = hip.matmul
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[M]] : tensor<2x3xf32>)
// CHECK: hip.add({{.*}}) ins(%[[T]], %{{.*}} : tensor<3x2xf32>, tensor<3x2xf32>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<2x4xf32>,
                      %y: tensor<4x3xf32>, %c: tensor<3x2xf32>)
    -> tensor<3x2xf32> {
  %me = tensor.empty() : tensor<2x3xf32>
  %m = hip.matmul(%ctx) ins(%x, %y : tensor<2x4xf32>, tensor<4x3xf32>)
      outs(%me : tensor<2x3xf32>) : tensor<2x3xf32>
  %te = tensor.empty() : tensor<3x2xf32>
  %t = hip.transpose(%ctx) ins(%m : tensor<2x3xf32>)
      outs(%te : tensor<3x2xf32>) {perm = [1, 0]} : tensor<3x2xf32>
  %ae = tensor.empty() : tensor<3x2xf32>
  %a = hip.add(%ctx) ins(%t, %c : tensor<3x2xf32>, tensor<3x2xf32>)
      outs(%ae : tensor<3x2xf32>) -> tensor<3x2xf32>
  return %a : tensor<3x2xf32>
}

// -----

// The add's result has two uses, which share one transpose: one copy is
// enough, and a copy per use would store the same tensor twice.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins({{.*}} : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<1x2x3xf32>)
// CHECK-NOT: hip.transpose
// CHECK: return %[[T]], %[[T]] : tensor<1x3x2xf32>, tensor<1x3x2xf32>
func.func @main_graph(%ctx: !hip.context, %r: tensor<1x2x3xf32>)
    -> (tensor<1x3x2xf32>, tensor<1x3x2xf32>) {
  %te = tensor.empty() : tensor<1x3x2xf32>
  %t = hip.transpose(%ctx) ins(%r : tensor<1x2x3xf32>)
      outs(%te : tensor<1x3x2xf32>) {perm = [0, 2, 1]} : tensor<1x3x2xf32>
  %c = hip.constant {value = dense<1.0> : tensor<1x3x2xf32>} : tensor<1x3x2xf32>
  %ae = tensor.empty() : tensor<1x3x2xf32>
  %a = hip.add(%ctx) ins(%t, %c : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
      outs(%ae : tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
  return %a, %a : tensor<1x3x2xf32>, tensor<1x3x2xf32>
}
