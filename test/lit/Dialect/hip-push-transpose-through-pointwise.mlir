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
// 5. Chaining: the new transpose keeps moving down a chain of pointwise ops.
// 6. The chain stops at an op that cannot be pushed through.
// 7. The transpose reads a function argument or a slice, not a pointwise op:
//    stays, as in MIGraphX, which fires only between two pointwise ops.
// 8. The pointwise producer may be behind a collapse_shape.
// 9. A three-cycle permutation with distinct dimensions: the constant and the
//    rebuilt transpose both follow the whole permutation, not just a swap.
// ============================================================================

// RUN: hip-mlir-opt --split-input-file --hip-push-transpose-through-pointwise %s \
// RUN:   | FileCheck %s

// The constant is the transposed one. Element [0][j][i] of the new constant is
// element [0][i][j] of the old one, so [1 2; 3 4; 5 6] becomes [1 3 5; 2 4 6].
// The new constant is a fresh carrier: it must not repeat the old one's
// serialization_order or source_name, so its attribute list is only `value`.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%{{.*}} : tensor<1x2x3xf32>)
// CHECK-NOT: serialization_order
// CHECK: hip.constant {value = dense<{{\[\[\[}}1.000000e+00, 3.000000e+00, 5.000000e+00], [2.000000e+00, 4.000000e+00, 6.000000e+00]]]> : tensor<1x2x3xf32>} : tensor<1x2x3xf32>
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins({{.*}} : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
// CHECK: %[[O:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<1x2x3xf32>)
// CHECK: return %[[T]], %[[O]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x3xf32>)
    -> (tensor<1x3x2xf32>, tensor<1x3x2xf32>) {
  %re = tensor.empty() : tensor<1x2x3xf32>
  %r = hip.mul(%ctx) ins(%x, %x : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
      outs(%re : tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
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
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x3xf32>,
                      %c: tensor<1x3x2xf32>) -> tensor<1x3x2xf32> {
  %re = tensor.empty() : tensor<1x2x3xf32>
  %r = hip.mul(%ctx) ins(%x, %x : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
      outs(%re : tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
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
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x3xf32>)
    -> (tensor<1x3x2xf32>, tensor<1x3x2xf32>) {
  %re = tensor.empty() : tensor<1x2x3xf32>
  %r = hip.mul(%ctx) ins(%x, %x : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
      outs(%re : tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
  %te = tensor.empty() : tensor<1x3x2xf32>
  %t = hip.transpose(%ctx) ins(%r : tensor<1x2x3xf32>)
      outs(%te : tensor<1x3x2xf32>) {perm = [0, 2, 1]} : tensor<1x3x2xf32>
  %c = hip.constant {value = dense<1.0> : tensor<1x3x2xf32>} : tensor<1x3x2xf32>
  %ae = tensor.empty() : tensor<1x3x2xf32>
  %a = hip.add(%ctx) ins(%t, %c : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
      outs(%ae : tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
  return %a, %a : tensor<1x3x2xf32>, tensor<1x3x2xf32>
}

// -----

// Chaining: the transpose created below the first op moves below the second,
// so it ends up at the end of the chain and no transpose is left between the
// ops. The intermediate transposes are erased, not left as dead code.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins({{.*}} : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
// CHECK-NOT: hip.transpose
// CHECK: %[[M:.*]] = hip.mul({{.*}}) ins(%[[A]], {{.*}} : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[M]] : tensor<1x2x3xf32>)
// CHECK-NOT: hip.transpose
// CHECK: return %[[T]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x3xf32>)
    -> tensor<1x3x2xf32> {
  %re = tensor.empty() : tensor<1x2x3xf32>
  %r = hip.mul(%ctx) ins(%x, %x : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
      outs(%re : tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
  %te = tensor.empty() : tensor<1x3x2xf32>
  %t = hip.transpose(%ctx) ins(%r : tensor<1x2x3xf32>)
      outs(%te : tensor<1x3x2xf32>) {perm = [0, 2, 1]} : tensor<1x3x2xf32>
  %c1 = hip.constant {value = dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]> : tensor<1x3x2xf32>} : tensor<1x3x2xf32>
  %ae = tensor.empty() : tensor<1x3x2xf32>
  %a = hip.add(%ctx) ins(%t, %c1 : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
      outs(%ae : tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
  %c2 = hip.constant {value = dense<[[[7.0, 8.0], [9.0, 1.0], [2.0, 3.0]]]> : tensor<1x3x2xf32>} : tensor<1x3x2xf32>
  %me = tensor.empty() : tensor<1x3x2xf32>
  %m = hip.mul(%ctx) ins(%a, %c2 : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
      outs(%me : tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
  return %m : tensor<1x3x2xf32>
}

// -----

// The chain stops at an op that cannot be pushed through: the second add reads
// a function argument, so the transpose stays between the two adds.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins({{.*}} : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<1x2x3xf32>)
// CHECK: hip.add({{.*}}) ins(%[[T]], %{{.*}} : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
func.func @main_graph(%ctx: !hip.context, %p: tensor<1x2x3xf32>,
                      %x: tensor<1x3x2xf32>) -> tensor<1x3x2xf32> {
  %re = tensor.empty() : tensor<1x2x3xf32>
  %r = hip.mul(%ctx) ins(%p, %p : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
      outs(%re : tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
  %te = tensor.empty() : tensor<1x3x2xf32>
  %t = hip.transpose(%ctx) ins(%r : tensor<1x2x3xf32>)
      outs(%te : tensor<1x3x2xf32>) {perm = [0, 2, 1]} : tensor<1x3x2xf32>
  %c1 = hip.constant {value = dense<1.0> : tensor<1x3x2xf32>} : tensor<1x3x2xf32>
  %ae = tensor.empty() : tensor<1x3x2xf32>
  %a = hip.add(%ctx) ins(%t, %c1 : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
      outs(%ae : tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
  %be = tensor.empty() : tensor<1x3x2xf32>
  %b = hip.add(%ctx) ins(%a, %x : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
      outs(%be : tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
  return %b : tensor<1x3x2xf32>
}

// -----

// The transpose reads a function argument, so no pointwise op produces it:
// there is nothing to share the layout with, and the add stays.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%{{.*}} : tensor<1x2x3xf32>)
// CHECK: hip.add({{.*}}) ins(%[[T]], %{{.*}} : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x3xf32>)
    -> tensor<1x3x2xf32> {
  %te = tensor.empty() : tensor<1x3x2xf32>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x2x3xf32>)
      outs(%te : tensor<1x3x2xf32>) {perm = [0, 2, 1]} : tensor<1x3x2xf32>
  %c = hip.constant {value = dense<1.0> : tensor<1x3x2xf32>} : tensor<1x3x2xf32>
  %ae = tensor.empty() : tensor<1x3x2xf32>
  %a = hip.add(%ctx) ins(%t, %c : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
      outs(%ae : tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
  return %a : tensor<1x3x2xf32>
}

// -----

// A slice is not a pointwise op either.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[S:.*]] = tensor.extract_slice
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[S]] : tensor<1x2x3xf32>)
// CHECK: hip.add({{.*}}) ins(%[[T]], %{{.*}} : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x3xf32>)
    -> tensor<1x3x2xf32> {
  %s = tensor.extract_slice %x[0, 0, 0] [1, 2, 3] [1, 1, 1]
      : tensor<1x4x3xf32> to tensor<1x2x3xf32>
  %te = tensor.empty() : tensor<1x3x2xf32>
  %t = hip.transpose(%ctx) ins(%s : tensor<1x2x3xf32>)
      outs(%te : tensor<1x3x2xf32>) {perm = [0, 2, 1]} : tensor<1x3x2xf32>
  %c = hip.constant {value = dense<1.0> : tensor<1x3x2xf32>} : tensor<1x3x2xf32>
  %ae = tensor.empty() : tensor<1x3x2xf32>
  %a = hip.add(%ctx) ins(%t, %c : tensor<1x3x2xf32>, tensor<1x3x2xf32>)
      outs(%ae : tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
  return %a : tensor<1x3x2xf32>
}

// -----

// A collapse_shape between the producer and the transpose does not hide the
// pointwise producer: the add moves below the transpose.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.mul
// CHECK: %[[C:.*]] = tensor.collapse_shape
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins(%[[C]], %{{.*}} : tensor<2x3xf32>, tensor<2x3xf32>)
// CHECK: hip.transpose({{.*}}) ins(%[[A]] : tensor<2x3xf32>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x3xf32>)
    -> tensor<3x2xf32> {
  %re = tensor.empty() : tensor<1x2x3xf32>
  %r = hip.mul(%ctx) ins(%x, %x : tensor<1x2x3xf32>, tensor<1x2x3xf32>)
      outs(%re : tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
  %v = tensor.collapse_shape %r [[0, 1], [2]]
      : tensor<1x2x3xf32> into tensor<2x3xf32>
  %te = tensor.empty() : tensor<3x2xf32>
  %t = hip.transpose(%ctx) ins(%v : tensor<2x3xf32>)
      outs(%te : tensor<3x2xf32>) {perm = [1, 0]} : tensor<3x2xf32>
  %c = hip.constant {value = dense<1.0> : tensor<3x2xf32>} : tensor<3x2xf32>
  %ae = tensor.empty() : tensor<3x2xf32>
  %a = hip.add(%ctx) ins(%t, %c : tensor<3x2xf32>, tensor<3x2xf32>)
      outs(%ae : tensor<3x2xf32>) -> tensor<3x2xf32>
  return %a : tensor<3x2xf32>
}
// -----

// A three-cycle permutation with distinct dimensions. The constant is the
// transposed shape 3x4x2 and the input is 2x3x4, so only the full permutation
// [1, 2, 0] maps one onto the other. Element [j0][j1][j2] of the new constant
// is element [j1][j2][j0] of the old one, and the transpose after the add is
// rebuilt with the same permutation.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: hip.constant {value = dense<{{\[\[\[}}1.000000e+00, 3.000000e+00, 5.000000e+00, 7.000000e+00], [9.000000e+00, 1.100000e+01, 1.300000e+01, 1.500000e+01], [1.700000e+01, 1.900000e+01, 2.100000e+01, 2.300000e+01]], {{\[\[}}2.000000e+00, 4.000000e+00, 6.000000e+00, 8.000000e+00], [1.000000e+01, 1.200000e+01, 1.400000e+01, 1.600000e+01], [1.800000e+01, 2.000000e+01, 2.200000e+01, 2.400000e+01]]]> : tensor<2x3x4xf32>} : tensor<2x3x4xf32>
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins({{.*}}, {{.*}} : tensor<2x3x4xf32>, tensor<2x3x4xf32>)
// CHECK: %[[O:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<2x3x4xf32>)
// CHECK-SAME: {perm = [1, 2, 0]}
// CHECK: return %[[O]] : tensor<3x4x2xf32>
func.func @main_graph(%ctx: !hip.context, %x: tensor<2x3x4xf32>)
    -> tensor<3x4x2xf32> {
  %re = tensor.empty() : tensor<2x3x4xf32>
  %r = hip.mul(%ctx) ins(%x, %x : tensor<2x3x4xf32>, tensor<2x3x4xf32>)
      outs(%re : tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
  %te = tensor.empty() : tensor<3x4x2xf32>
  %t = hip.transpose(%ctx) ins(%r : tensor<2x3x4xf32>)
      outs(%te : tensor<3x4x2xf32>) {perm = [1, 2, 0]} : tensor<3x4x2xf32>
  %c = hip.constant {value = dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], [[9.0, 10.0], [11.0, 12.0], [13.0, 14.0], [15.0, 16.0]], [[17.0, 18.0], [19.0, 20.0], [21.0, 22.0], [23.0, 24.0]]]> : tensor<3x4x2xf32>} : tensor<3x4x2xf32>
  %ae = tensor.empty() : tensor<3x4x2xf32>
  %a = hip.add(%ctx) ins(%t, %c : tensor<3x4x2xf32>, tensor<3x4x2xf32>)
      outs(%ae : tensor<3x4x2xf32>) -> tensor<3x4x2xf32>
  return %a : tensor<3x4x2xf32>
}
