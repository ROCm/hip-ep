// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.matmul + row-bias hip.add -> hip.matmul with a bias operand. The pattern
// checks structure only (shapes, single use, one element type) and not whether
// a kernel exists.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// The op keeps A's rank-3 shape: no reshape, no gemm.

// CHECK-LABEL: func.func @rank3
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<1x196x512xf16>, %[[W:.*]]: tensor<512x1536xf16>, %[[BIAS:.*]]: tensor<1536xf16>)
// CHECK:         %[[Y:.*]] = hip.matmul(%[[CTX]]) ins(%[[A]], %[[W]], %[[BIAS]] : tensor<1x196x512xf16>, tensor<512x1536xf16>, tensor<1536xf16>) outs(%{{.*}} : tensor<1x196x1536xf16>) : tensor<1x196x1536xf16>
// CHECK-NEXT:    return %[[Y]]
// CHECK-NOT:     hip.add
// CHECK-NOT:     hip.gemm
// CHECK-NOT:     tensor.collapse_shape
// CHECK-NOT:     tensor.expand_shape
func.func @rank3(%ctx: !hip.context, %a: tensor<1x196x512xf16>, %w: tensor<512x1536xf16>, %bias: tensor<1536xf16>)
    -> tensor<1x196x1536xf16> {
  %e0 = tensor.empty() : tensor<1x196x1536xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<1x196x512xf16>, tensor<512x1536xf16>)
      outs(%e0 : tensor<1x196x1536xf16>) : tensor<1x196x1536xf16>
  %e1 = tensor.empty() : tensor<1x196x1536xf16>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<1x196x1536xf16>, tensor<1536xf16>)
      outs(%e1 : tensor<1x196x1536xf16>) -> tensor<1x196x1536xf16>
  return %y : tensor<1x196x1536xf16>
}

// -----

// Addition commutes, a [1, N] bias collapses to [N], and transB carries over.

// CHECK-LABEL: func.func @rank2_bias_first
// CHECK:         %[[B1:.*]] = tensor.collapse_shape %{{.*}} {{\[\[}}0, 1]] : tensor<1x6xf16> into tensor<6xf16>
// CHECK:         hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[B1]] : {{.*}}) outs(%{{.*}} : tensor<4x6xf16>) {transB = 1 : i64} : tensor<4x6xf16>
// CHECK-NOT:     hip.add
func.func @rank2_bias_first(%ctx: !hip.context, %a: tensor<4x8xf16>, %w: tensor<6x8xf16>, %bias: tensor<1x6xf16>)
    -> tensor<4x6xf16> {
  %e0 = tensor.empty() : tensor<4x6xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<4x8xf16>, tensor<6x8xf16>)
      outs(%e0 : tensor<4x6xf16>) {transB = 1 : i64} : tensor<4x6xf16>
  %e1 = tensor.empty() : tensor<4x6xf16>
  %y = hip.add(%ctx) ins(%bias, %m : tensor<1x6xf16>, tensor<4x6xf16>)
      outs(%e1 : tensor<4x6xf16>) -> tensor<4x6xf16>
  return %y : tensor<4x6xf16>
}

// -----

// A dynamic extent is fine: the leading dims fold at lowering, and the add's
// init (which carries the dynamic size) becomes the matmul's.

// CHECK-LABEL: func.func @dynamic_batch
// CHECK:         hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<?x196x512x{{.*}}>, tensor<512x1536x{{.*}}>, tensor<1536x{{.*}}>) outs(%{{.*}} : tensor<?x196x1536x{{.*}}>)
// CHECK-NOT:     hip.add
func.func @dynamic_batch(%ctx: !hip.context, %a: tensor<?x196x512xf16>, %w: tensor<512x1536xf16>, %bias: tensor<1536xf16>, %d: index)
    -> tensor<?x196x1536xf16> {
  %e0 = tensor.empty(%d) : tensor<?x196x1536xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<?x196x512xf16>, tensor<512x1536xf16>)
      outs(%e0 : tensor<?x196x1536xf16>) : tensor<?x196x1536xf16>
  %e1 = tensor.empty(%d) : tensor<?x196x1536xf16>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<?x196x1536xf16>, tensor<1536xf16>)
      outs(%e1 : tensor<?x196x1536xf16>) -> tensor<?x196x1536xf16>
  return %y : tensor<?x196x1536xf16>
}

// -----

// A second user of the matmul result keeps the matmul alive, so the add stays.

// CHECK-LABEL: func.func @two_users
// CHECK:         hip.matmul
// CHECK:         hip.add
func.func @two_users(%ctx: !hip.context, %a: tensor<4x8xf16>, %w: tensor<8x6xf16>, %bias: tensor<6xf16>)
    -> (tensor<4x6xf16>, tensor<4x6xf16>) {
  %e0 = tensor.empty() : tensor<4x6xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<4x8xf16>, tensor<8x6xf16>)
      outs(%e0 : tensor<4x6xf16>) : tensor<4x6xf16>
  %e1 = tensor.empty() : tensor<4x6xf16>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<4x6xf16>, tensor<6xf16>)
      outs(%e1 : tensor<4x6xf16>) -> tensor<4x6xf16>
  return %y, %m : tensor<4x6xf16>, tensor<4x6xf16>
}

// -----

// Only a row bias is a bias: a full [M, N] addend is a residual add.

// CHECK-LABEL: func.func @residual_not_bias
// CHECK:         hip.matmul
// CHECK:         hip.add
func.func @residual_not_bias(%ctx: !hip.context, %a: tensor<4x8xf16>, %w: tensor<8x6xf16>, %bias: tensor<4x6xf16>)
    -> tensor<4x6xf16> {
  %e0 = tensor.empty() : tensor<4x6xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<4x8xf16>, tensor<8x6xf16>)
      outs(%e0 : tensor<4x6xf16>) : tensor<4x6xf16>
  %e1 = tensor.empty() : tensor<4x6xf16>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<4x6xf16>, tensor<4x6xf16>)
      outs(%e1 : tensor<4x6xf16>) -> tensor<4x6xf16>
  return %y : tensor<4x6xf16>
}

// -----

// Folding A's leading dims into the rows needs them outermost: transA with a
// rank-3 A stays unfused.

// CHECK-LABEL: func.func @rank3_trans_a
// CHECK:         hip.matmul
// CHECK:         hip.add
func.func @rank3_trans_a(%ctx: !hip.context, %a: tensor<2x8x4xf16>, %w: tensor<8x6xf16>, %bias: tensor<6xf16>)
    -> tensor<2x4x6xf16> {
  %e0 = tensor.empty() : tensor<2x4x6xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<2x8x4xf16>, tensor<8x6xf16>)
      outs(%e0 : tensor<2x4x6xf16>) {transA = 1 : i64} : tensor<2x4x6xf16>
  %e1 = tensor.empty() : tensor<2x4x6xf16>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<2x4x6xf16>, tensor<6xf16>)
      outs(%e1 : tensor<2x4x6xf16>) -> tensor<2x4x6xf16>
  return %y : tensor<2x4x6xf16>
}

// -----

// A rank-2 A with transA has no leading dims to fold, so it fuses; the lowering
// reads M and K through transA.

// CHECK-LABEL: func.func @rank2_trans_a
// CHECK:         hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<8x4x{{.*}}>, tensor<8x6x{{.*}}>, tensor<6x{{.*}}>) outs(%{{.*}} : tensor<4x6x{{.*}}>) {transA = 1 : i64}
// CHECK-NOT:     hip.add
func.func @rank2_trans_a(%ctx: !hip.context, %a: tensor<8x4xf16>,
                         %w: tensor<8x6xf16>, %bias: tensor<6xf16>)
    -> tensor<4x6xf16> {
  %e0 = tensor.empty() : tensor<4x6xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<8x4xf16>, tensor<8x6xf16>)
      outs(%e0 : tensor<4x6xf16>) {transA = 1 : i64} : tensor<4x6xf16>
  %e1 = tensor.empty() : tensor<4x6xf16>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<4x6xf16>, tensor<6xf16>)
      outs(%e1 : tensor<4x6xf16>) -> tensor<4x6xf16>
  return %y : tensor<4x6xf16>
}

// -----

// A rank-2 chain with A and B in their plain layout.

// CHECK-LABEL: func.func @float_fused
// CHECK:         hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<4x8xf16>, tensor<8x6xf16>, tensor<6xf16>) outs(%{{.*}} : tensor<4x6xf16>) : tensor<4x6xf16>
// CHECK-NOT:     hip.add
func.func @float_fused(%ctx: !hip.context, %a: tensor<4x8xf16>,
                       %w: tensor<8x6xf16>, %bias: tensor<6xf16>)
    -> tensor<4x6xf16> {
  %e0 = tensor.empty() : tensor<4x6xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<4x8xf16>, tensor<8x6xf16>)
      outs(%e0 : tensor<4x6xf16>) : tensor<4x6xf16>
  %e1 = tensor.empty() : tensor<4x6xf16>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<4x6xf16>, tensor<6xf16>)
      outs(%e1 : tensor<4x6xf16>) -> tensor<4x6xf16>
  return %y : tensor<4x6xf16>
}

// -----

// A float bias of another precision has no single meaning on the fused op.

// CHECK-LABEL: func.func @mixed_float_types
// CHECK:         hip.matmul
// CHECK:         hip.add
func.func @mixed_float_types(%ctx: !hip.context, %a: tensor<4x8xf16>,
                             %w: tensor<8x6xf16>, %bias: tensor<6xf32>)
    -> tensor<4x6xf16> {
  %e0 = tensor.empty() : tensor<4x6xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<4x8xf16>, tensor<8x6xf16>)
      outs(%e0 : tensor<4x6xf16>) : tensor<4x6xf16>
  %e1 = tensor.empty() : tensor<4x6xf16>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<4x6xf16>, tensor<6xf32>)
      outs(%e1 : tensor<4x6xf16>) -> tensor<4x6xf16>
  return %y : tensor<4x6xf16>
}

// -----

// An integer matmul cannot lower with a bias (GemmLowering has no integer
// types): the add stays.

// CHECK-LABEL: func.func @integer_not_fused
// CHECK:         hip.matmul
// CHECK:         hip.add
func.func @integer_not_fused(%ctx: !hip.context, %a: tensor<4x8xi32>, %w: tensor<8x6xi32>, %bias: tensor<6xi32>)
    -> tensor<4x6xi32> {
  %e0 = tensor.empty() : tensor<4x6xi32>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<4x8xi32>, tensor<8x6xi32>)
      outs(%e0 : tensor<4x6xi32>) : tensor<4x6xi32>
  %e1 = tensor.empty() : tensor<4x6xi32>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<4x6xi32>, tensor<6xi32>)
      outs(%e1 : tensor<4x6xi32>) -> tensor<4x6xi32>
  return %y : tensor<4x6xi32>
}

// -----

// A bias of another precision than the matmul is not fused.

// CHECK-LABEL: func.func @mixed_precision_not_fused
// CHECK:         hip.matmul
// CHECK:         hip.add
func.func @mixed_precision_not_fused(%ctx: !hip.context, %a: tensor<4x8xf16>, %w: tensor<8x6xf16>, %bias: tensor<6xf32>)
    -> tensor<4x6xf32> {
  %e0 = tensor.empty() : tensor<4x6xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<4x8xf16>, tensor<8x6xf16>)
      outs(%e0 : tensor<4x6xf16>) : tensor<4x6xf16>
  %e1 = tensor.empty() : tensor<4x6xf32>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<4x6xf16>, tensor<6xf32>)
      outs(%e1 : tensor<4x6xf32>) -> tensor<4x6xf32>
  return %y : tensor<4x6xf32>
}

// -----

// A and B of different precisions are not fused even when the result and the
// bias agree: the fused op's verifier requires one element type for all four.

// CHECK-LABEL: func.func @mixed_operand_types_not_fused
// CHECK:         hip.matmul
// CHECK-NOT:     ins({{.*}}, %{{.*}}, %{{.*}} :
// CHECK:         hip.add
func.func @mixed_operand_types_not_fused(%ctx: !hip.context, %a: tensor<4x8xf16>, %w: tensor<8x6xf32>, %bias: tensor<6xf16>)
    -> tensor<4x6xf16> {
  %e0 = tensor.empty() : tensor<4x6xf16>
  %m = hip.matmul(%ctx) ins(%a, %w : tensor<4x8xf16>, tensor<8x6xf32>)
      outs(%e0 : tensor<4x6xf16>) : tensor<4x6xf16>
  %e1 = tensor.empty() : tensor<4x6xf16>
  %y = hip.add(%ctx) ins(%m, %bias : tensor<4x6xf16>, tensor<6xf16>)
      outs(%e1 : tensor<4x6xf16>) -> tensor<4x6xf16>
  return %y : tensor<4x6xf16>
}
