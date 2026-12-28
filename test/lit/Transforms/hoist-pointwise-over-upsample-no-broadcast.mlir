// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-hoist-pointwise-over-upsample=over-broadcasts=false --verify-each | FileCheck %s

// hip-hoist-pointwise-over-upsample with over-broadcasts=false, as the shared
// ONNX-to-HIP head runs it: a pointwise op stays behind a hip.expand, which a
// rocMLIR kernel reads as a view, and still moves in front of a nearest
// resize.

// CHECK-LABEL: func.func @scalar_op_behind_expand
// CHECK: %[[X:.*]] = hip.expand(
// CHECK: %[[Y:.*]] = hip.mul(%{{.*}}) ins(%[[X]], %{{.*}} : tensor<1x8x16x16xf16>, tensor<f16>)
// CHECK: return %[[Y]]
func.func @scalar_op_behind_expand(%ctx: !hip.context, %a: tensor<1x8x1x1xf16>,
                                   %c: tensor<f16>) -> tensor<1x8x16x16xf16> {
  %shape = hip.constant {value = dense<[1, 8, 16, 16]> : tensor<4xi64>} : tensor<4xi64>
  %e0 = tensor.empty() : tensor<1x8x16x16xf16>
  %x = hip.expand(%ctx) ins(%a, %shape : tensor<1x8x1x1xf16>, tensor<4xi64>) outs(%e0 : tensor<1x8x16x16xf16>) : tensor<1x8x16x16xf16>
  %e1 = tensor.empty() : tensor<1x8x16x16xf16>
  %y = hip.mul(%ctx) ins(%x, %c : tensor<1x8x16x16xf16>, tensor<f16>) outs(%e1 : tensor<1x8x16x16xf16>) -> tensor<1x8x16x16xf16>
  return %y : tensor<1x8x16x16xf16>
}

// CHECK-LABEL: func.func @add_behind_two_expands
// CHECK: %[[XA:.*]] = hip.expand(
// CHECK: %[[XB:.*]] = hip.expand(
// CHECK: %[[Y:.*]] = hip.add(%{{.*}}) ins(%[[XA]], %[[XB]] : tensor<4x6xf32>, tensor<4x6xf32>)
// CHECK: return %[[Y]]
func.func @add_behind_two_expands(%ctx: !hip.context, %a: tensor<4x1xf32>,
                                  %b: tensor<4x1xf32>) -> tensor<4x6xf32> {
  %shape = hip.constant {value = dense<[4, 6]> : tensor<2xi64>} : tensor<2xi64>
  %e0 = tensor.empty() : tensor<4x6xf32>
  %xa = hip.expand(%ctx) ins(%a, %shape : tensor<4x1xf32>, tensor<2xi64>) outs(%e0 : tensor<4x6xf32>) : tensor<4x6xf32>
  %e1 = tensor.empty() : tensor<4x6xf32>
  %xb = hip.expand(%ctx) ins(%b, %shape : tensor<4x1xf32>, tensor<2xi64>) outs(%e1 : tensor<4x6xf32>) : tensor<4x6xf32>
  %e2 = tensor.empty() : tensor<4x6xf32>
  %y = hip.add(%ctx) ins(%xa, %xb : tensor<4x6xf32>, tensor<4x6xf32>) outs(%e2 : tensor<4x6xf32>) -> tensor<4x6xf32>
  return %y : tensor<4x6xf32>
}

// CHECK-LABEL: func.func @sigmoid_behind_resize
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<1x8x4x4xf16>)
// CHECK: %[[G:.*]] = hip.sigmoid(%[[CTX]]) ins(%[[A]] : tensor<1x8x4x4xf16>) outs(%{{.*}} : tensor<1x8x4x4xf16>) : tensor<1x8x4x4xf16>
// CHECK: %[[Y:.*]] = hip.resize(%[[CTX]]) ins(%[[G]] : tensor<1x8x4x4xf16>) outs(%{{.*}} : tensor<1x8x8x8xf16>)
// CHECK: return %[[Y]]
func.func @sigmoid_behind_resize(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>)
    -> tensor<1x8x8x8xf16> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x8x8x8xf16>
  %y = hip.sigmoid(%ctx) ins(%ra : tensor<1x8x8x8xf16>) outs(%e1 : tensor<1x8x8x8xf16>)
      : tensor<1x8x8x8xf16>
  return %y : tensor<1x8x8x8xf16>
}
