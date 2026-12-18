// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-normalize --split-input-file %s | FileCheck %s
// RUN: hip-mlir-opt --hip-normalize --hip-normalize --split-input-file %s | FileCheck %s

// A hip broadcast op of static rank > 4 becomes the same op at rank <= 4 on
// contiguous axis groups, with the operands (right-aligned first) and the
// destination collapsed and the result expanded. Rank <= 4, dynamic and
// unpackable cases stay.

// -----

// CHECK-LABEL: func.func @add_same_shape_rank6
// CHECK: %[[A:.*]] = tensor.collapse_shape %arg1 {{\[\[}}0], [1], [2], [3, 4, 5]] : tensor<2x3x4x5x6x7xf32> into tensor<2x3x4x210xf32>
// CHECK: %[[B:.*]] = tensor.collapse_shape %arg2 {{\[\[}}0], [1], [2], [3, 4, 5]] : tensor<2x3x4x5x6x7xf32> into tensor<2x3x4x210xf32>
// CHECK: %[[E:.*]] = tensor.empty() : tensor<2x3x4x210xf32>
// CHECK: %[[R:.*]] = hip.add(%arg0) ins(%[[A]], %[[B]] : tensor<2x3x4x210xf32>, tensor<2x3x4x210xf32>) outs(%[[E]] : tensor<2x3x4x210xf32>) -> tensor<2x3x4x210xf32>
// CHECK: %[[Y:.*]] = tensor.expand_shape %[[R]] {{\[\[}}0], [1], [2], [3, 4, 5]] output_shape [2, 3, 4, 5, 6, 7] : tensor<2x3x4x210xf32> into tensor<2x3x4x5x6x7xf32>
// CHECK: return %[[Y]]
func.func @add_same_shape_rank6(%ctx: !hip.context, %A: tensor<2x3x4x5x6x7xf32>, %B: tensor<2x3x4x5x6x7xf32>) -> tensor<2x3x4x5x6x7xf32> {
  %E = tensor.empty() : tensor<2x3x4x5x6x7xf32>
  %Y = hip.add(%ctx) ins(%A, %B : tensor<2x3x4x5x6x7xf32>, tensor<2x3x4x5x6x7xf32>) outs(%E : tensor<2x3x4x5x6x7xf32>) -> tensor<2x3x4x5x6x7xf32>
  return %Y : tensor<2x3x4x5x6x7xf32>
}

// -----

// CHECK-LABEL: func.func @sub_rhs_rank1_to_5
// CHECK: tensor.collapse_shape %arg1 {{\[\[}}0], [1], [2, 3], [4]] : tensor<2x3x4x5x6xf32> into tensor<2x3x20x6xf32>
// CHECK: tensor.expand_shape %arg2 {{\[\[}}0, 1, 2, 3, 4]] output_shape [1, 1, 1, 1, 6] : tensor<6xf32> into tensor<1x1x1x1x6xf32>
// CHECK: tensor.collapse_shape {{.*}} {{\[\[}}0], [1], [2, 3], [4]] : tensor<1x1x1x1x6xf32> into tensor<1x1x1x6xf32>
// CHECK: hip.sub
// CHECK-SAME: ins({{.*}} : tensor<2x3x20x6xf32>, tensor<1x1x1x6xf32>) outs({{.*}} : tensor<2x3x20x6xf32>) : tensor<2x3x20x6xf32>
// CHECK: tensor.expand_shape {{.*}} output_shape [2, 3, 4, 5, 6]
func.func @sub_rhs_rank1_to_5(%ctx: !hip.context, %A: tensor<2x3x4x5x6xf32>, %B: tensor<6xf32>) -> tensor<2x3x4x5x6xf32> {
  %E = tensor.empty() : tensor<2x3x4x5x6xf32>
  %Y = hip.sub(%ctx) ins(%A, %B : tensor<2x3x4x5x6xf32>, tensor<6xf32>) outs(%E : tensor<2x3x4x5x6xf32>) : tensor<2x3x4x5x6xf32>
  return %Y : tensor<2x3x4x5x6xf32>
}

// -----

// CHECK-LABEL: func.func @mul_rhs_rank2_to_6
// CHECK: hip.mul
// CHECK-SAME: ins({{.*}} : tensor<2x3x20x42xf32>, tensor<1x1x1x42xf32>) outs({{.*}} : tensor<2x3x20x42xf32>) -> tensor<2x3x20x42xf32>
// CHECK: tensor.expand_shape {{.*}} output_shape [2, 3, 4, 5, 6, 7]
func.func @mul_rhs_rank2_to_6(%ctx: !hip.context, %A: tensor<2x3x4x5x6x7xf32>, %B: tensor<6x7xf32>) -> tensor<2x3x4x5x6x7xf32> {
  %E = tensor.empty() : tensor<2x3x4x5x6x7xf32>
  %Y = hip.mul(%ctx) ins(%A, %B : tensor<2x3x4x5x6x7xf32>, tensor<6x7xf32>) outs(%E : tensor<2x3x4x5x6x7xf32>) -> tensor<2x3x4x5x6x7xf32>
  return %Y : tensor<2x3x4x5x6x7xf32>
}

// -----

// CHECK-LABEL: func.func @div_rank0_rhs
// CHECK-NOT: tensor.collapse_shape %arg2
// CHECK: hip.div(%arg0) ins({{.*}}, %arg2 : tensor<2x3x4x210xf32>, tensor<f32>) outs({{.*}} : tensor<2x3x4x210xf32>) : tensor<2x3x4x210xf32>
func.func @div_rank0_rhs(%ctx: !hip.context, %A: tensor<2x3x4x5x6x7xf32>, %B: tensor<f32>) -> tensor<2x3x4x5x6x7xf32> {
  %E = tensor.empty() : tensor<2x3x4x5x6x7xf32>
  %Y = hip.div(%ctx) ins(%A, %B : tensor<2x3x4x5x6x7xf32>, tensor<f32>) outs(%E : tensor<2x3x4x5x6x7xf32>) : tensor<2x3x4x5x6x7xf32>
  return %Y : tensor<2x3x4x5x6x7xf32>
}

// -----

// CHECK-LABEL: func.func @max_dest_argument
// CHECK: %[[D:.*]] = tensor.collapse_shape %arg3 {{\[\[}}0], [1], [2], [3, 4]] : tensor<2x3x4x5x6xf32> into tensor<2x3x4x30xf32>
// CHECK: hip.max(%arg0) ins({{.*}} : tensor<1x1x4x30xf32>, tensor<2x3x4x30xf32>) outs(%[[D]] : tensor<2x3x4x30xf32>) : tensor<2x3x4x30xf32>
func.func @max_dest_argument(%ctx: !hip.context, %A: tensor<1x1x4x5x6xf32>, %B: tensor<2x3x4x5x6xf32>, %E: tensor<2x3x4x5x6xf32>) -> tensor<2x3x4x5x6xf32> {
  %Y = hip.max(%ctx) ins(%A, %B : tensor<1x1x4x5x6xf32>, tensor<2x3x4x5x6xf32>) outs(%E : tensor<2x3x4x5x6xf32>) : tensor<2x3x4x5x6xf32>
  return %Y : tensor<2x3x4x5x6xf32>
}

// -----

// CHECK-LABEL: func.func @min_both_broadcast
// CHECK: hip.min
// CHECK-SAME: ins({{.*}} : tensor<2x1x1x30xf32>, tensor<2x3x4x1xf32>) outs({{.*}} : tensor<2x3x4x30xf32>) : tensor<2x3x4x30xf32>
func.func @min_both_broadcast(%ctx: !hip.context, %A: tensor<2x1x1x5x6xf32>, %B: tensor<2x3x4x1x1xf32>) -> tensor<2x3x4x5x6xf32> {
  %E = tensor.empty() : tensor<2x3x4x5x6xf32>
  %Y = hip.min(%ctx) ins(%A, %B : tensor<2x1x1x5x6xf32>, tensor<2x3x4x1x1xf32>) outs(%E : tensor<2x3x4x5x6xf32>) : tensor<2x3x4x5x6xf32>
  return %Y : tensor<2x3x4x5x6xf32>
}

// -----

// CHECK-LABEL: func.func @add_rhs_rank1_i32
// CHECK: tensor.collapse_shape %arg1 {{\[\[}}0], [1], [2, 3], [4]] : tensor<2x3x4x5x6xi32> into tensor<2x3x20x6xi32>
// CHECK: tensor.expand_shape %arg2 {{\[\[}}0, 1, 2, 3, 4]] output_shape [1, 1, 1, 1, 6] : tensor<6xi32> into tensor<1x1x1x1x6xi32>
// CHECK: tensor.collapse_shape {{.*}} {{\[\[}}0], [1], [2, 3], [4]] : tensor<1x1x1x1x6xi32> into tensor<1x1x1x6xi32>
// CHECK: hip.add
// CHECK-SAME: ins({{.*}} : tensor<2x3x20x6xi32>, tensor<1x1x1x6xi32>) outs({{.*}} : tensor<2x3x20x6xi32>) -> tensor<2x3x20x6xi32>
// CHECK: tensor.expand_shape {{.*}} {{\[\[}}0], [1], [2, 3], [4]] output_shape [2, 3, 4, 5, 6] : tensor<2x3x20x6xi32> into tensor<2x3x4x5x6xi32>
func.func @add_rhs_rank1_i32(%ctx: !hip.context, %A: tensor<2x3x4x5x6xi32>, %B: tensor<6xi32>) -> tensor<2x3x4x5x6xi32> {
  %E = tensor.empty() : tensor<2x3x4x5x6xi32>
  %Y = hip.add(%ctx) ins(%A, %B : tensor<2x3x4x5x6xi32>, tensor<6xi32>) outs(%E : tensor<2x3x4x5x6xi32>) -> tensor<2x3x4x5x6xi32>
  return %Y : tensor<2x3x4x5x6xi32>
}

// -----

// CHECK-LABEL: func.func @and_rhs_rank1_i1
// CHECK: tensor.empty() : tensor<2x3x20x6xi1>
// CHECK: hip.and
// CHECK-SAME: ins({{.*}} : tensor<2x3x20x6xi1>, tensor<1x1x1x6xi1>) outs({{.*}} : tensor<2x3x20x6xi1>) : tensor<2x3x20x6xi1>
func.func @and_rhs_rank1_i1(%ctx: !hip.context, %A: tensor<2x3x4x5x6xi1>, %B: tensor<6xi1>) -> tensor<2x3x4x5x6xi1> {
  %E = tensor.empty() : tensor<2x3x4x5x6xi1>
  %Y = hip.and(%ctx) ins(%A, %B : tensor<2x3x4x5x6xi1>, tensor<6xi1>) outs(%E : tensor<2x3x4x5x6xi1>) : tensor<2x3x4x5x6xi1>
  return %Y : tensor<2x3x4x5x6xi1>
}

// -----

// CHECK-LABEL: func.func @or_same_shape_i1
// CHECK: hip.or
// CHECK-SAME: tensor<2x3x4x30xi1>
// CHECK: tensor.expand_shape {{.*}} {{\[\[}}0], [1], [2], [3, 4]] output_shape [2, 3, 4, 5, 6]
func.func @or_same_shape_i1(%ctx: !hip.context, %A: tensor<2x3x4x5x6xi1>, %B: tensor<2x3x4x5x6xi1>) -> tensor<2x3x4x5x6xi1> {
  %E = tensor.empty() : tensor<2x3x4x5x6xi1>
  %Y = hip.or(%ctx) ins(%A, %B : tensor<2x3x4x5x6xi1>, tensor<2x3x4x5x6xi1>) outs(%E : tensor<2x3x4x5x6xi1>) : tensor<2x3x4x5x6xi1>
  return %Y : tensor<2x3x4x5x6xi1>
}

// -----

// CHECK-LABEL: func.func @equal_rank0_rhs
// CHECK: hip.equal(%arg0) ins({{.*}}, %arg2 : tensor<2x3x4x30xf32>, tensor<f32>) outs({{.*}} : tensor<2x3x4x30xi1>) : tensor<2x3x4x30xi1>
func.func @equal_rank0_rhs(%ctx: !hip.context, %A: tensor<2x3x4x5x6xf32>, %B: tensor<f32>) -> tensor<2x3x4x5x6xi1> {
  %E = tensor.empty() : tensor<2x3x4x5x6xi1>
  %Y = hip.equal(%ctx) ins(%A, %B : tensor<2x3x4x5x6xf32>, tensor<f32>) outs(%E : tensor<2x3x4x5x6xi1>) : tensor<2x3x4x5x6xi1>
  return %Y : tensor<2x3x4x5x6xi1>
}

// -----

// CHECK-LABEL: func.func @less_lhs_broadcast
// CHECK: hip.less
// CHECK-SAME: ins({{.*}} : tensor<1x1x4x30xf32>, tensor<2x3x4x30xf32>) outs({{.*}} : tensor<2x3x4x30xi1>) : tensor<2x3x4x30xi1>
func.func @less_lhs_broadcast(%ctx: !hip.context, %A: tensor<1x1x4x5x6xf32>, %B: tensor<2x3x4x5x6xf32>) -> tensor<2x3x4x5x6xi1> {
  %E = tensor.empty() : tensor<2x3x4x5x6xi1>
  %Y = hip.less(%ctx) ins(%A, %B : tensor<1x1x4x5x6xf32>, tensor<2x3x4x5x6xf32>) outs(%E : tensor<2x3x4x5x6xi1>) : tensor<2x3x4x5x6xi1>
  return %Y : tensor<2x3x4x5x6xi1>
}

// -----

// CHECK-LABEL: func.func @mod_fmod_kept
// CHECK: hip.mod
// CHECK-SAME: ins({{.*}} : tensor<2x3x20x42xf32>, tensor<1x1x1x42xf32>) outs({{.*}} : tensor<2x3x20x42xf32>) {fmod = 1 : i64} : tensor<2x3x20x42xf32>
func.func @mod_fmod_kept(%ctx: !hip.context, %A: tensor<2x3x4x5x6x7xf32>, %B: tensor<6x7xf32>) -> tensor<2x3x4x5x6x7xf32> {
  %E = tensor.empty() : tensor<2x3x4x5x6x7xf32>
  %Y = hip.mod(%ctx) ins(%A, %B : tensor<2x3x4x5x6x7xf32>, tensor<6x7xf32>) outs(%E : tensor<2x3x4x5x6x7xf32>) {fmod = 1 : i64} : tensor<2x3x4x5x6x7xf32>
  return %Y : tensor<2x3x4x5x6x7xf32>
}

// -----

// CHECK-LABEL: func.func @add_rank4_unchanged
// CHECK-NOT: tensor.collapse_shape
// CHECK-NOT: tensor.expand_shape
// CHECK: hip.add(%arg0) ins(%arg1, %arg2 : tensor<2x3x4x5xf32>, tensor<5xf32>)
func.func @add_rank4_unchanged(%ctx: !hip.context, %A: tensor<2x3x4x5xf32>, %B: tensor<5xf32>) -> tensor<2x3x4x5xf32> {
  %E = tensor.empty() : tensor<2x3x4x5xf32>
  %Y = hip.add(%ctx) ins(%A, %B : tensor<2x3x4x5xf32>, tensor<5xf32>) outs(%E : tensor<2x3x4x5xf32>) -> tensor<2x3x4x5xf32>
  return %Y : tensor<2x3x4x5xf32>
}

// -----

// CHECK-LABEL: func.func @add_dynamic_rank5
// CHECK-NOT: tensor.collapse_shape
// CHECK: hip.add
func.func @add_dynamic_rank5(%ctx: !hip.context, %A: tensor<?x2x3x4x5xf32>, %B: tensor<1x2x3x4x5xf32>, %E: tensor<?x2x3x4x5xf32>) -> tensor<?x2x3x4x5xf32> {
  %Y = hip.add(%ctx) ins(%A, %B : tensor<?x2x3x4x5xf32>, tensor<1x2x3x4x5xf32>) outs(%E : tensor<?x2x3x4x5xf32>) -> tensor<?x2x3x4x5xf32>
  return %Y : tensor<?x2x3x4x5xf32>
}

// -----

// CHECK-LABEL: func.func @mul_unpackable_rank6
// CHECK-NOT: tensor.collapse_shape
// CHECK: hip.mul(%arg0) ins(%arg1, %arg2 : tensor<2x1x3x1x5x1xf32>, tensor<1x2x1x4x1x6xf32>)
func.func @mul_unpackable_rank6(%ctx: !hip.context, %A: tensor<2x1x3x1x5x1xf32>, %B: tensor<1x2x1x4x1x6xf32>) -> tensor<2x2x3x4x5x6xf32> {
  %E = tensor.empty() : tensor<2x2x3x4x5x6xf32>
  %Y = hip.mul(%ctx) ins(%A, %B : tensor<2x1x3x1x5x1xf32>, tensor<1x2x1x4x1x6xf32>) outs(%E : tensor<2x2x3x4x5x6xf32>) -> tensor<2x2x3x4x5x6xf32>
  return %Y : tensor<2x2x3x4x5x6xf32>
}

// -----

// CHECK-LABEL: func.func @add_memref_rank5
// CHECK-NOT: tensor.collapse_shape
// CHECK: hip.add
func.func @add_memref_rank5(%ctx: !hip.context, %A: memref<2x3x4x5x6xf32>, %B: memref<2x3x4x5x6xf32>, %C: memref<2x3x4x5x6xf32>) {
  hip.add(%ctx) ins(%A, %B : memref<2x3x4x5x6xf32>, memref<2x3x4x5x6xf32>) outs(%C : memref<2x3x4x5x6xf32>)
  return
}
