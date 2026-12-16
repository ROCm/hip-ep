// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// SiLU and Swish written out as a sigmoid and multiplies become one hip.swish:
// x * sigmoid(x) with alpha 1, x * sigmoid(alpha * x) with a scalar constant
// alpha. Every multiply commutes. Through a quantized graph, a per-tensor
// requantization round trip between two ops is looked through and the
// per-consumer dequantizes of x count as x; two dequantizes of one tensor
// with different scales make alpha the ratio of the scales. A SiLU whose
// product only feeds another multiply is the gate of a gated activation and
// is left to SwiGLU. Chains that are not exactly SiLU or Swish, or whose
// temporaries have another user, stay as they are.

// CHECK-LABEL: func.func @silu
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x8xf32>)
// CHECK-NOT: hip.sigmoid
// CHECK-NOT: hip.mul
// CHECK: %[[Y:.*]] = hip.swish(%[[CTX]]) ins(%[[X]] : tensor<2x8xf32>) outs(%{{.*}} : tensor<2x8xf32>) : tensor<2x8xf32>
// CHECK-NEXT: return %[[Y]]
func.func @silu(%ctx: !hip.context, %x: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %e0 = tensor.empty() : tensor<2x8xf32>
  %s = hip.sigmoid(%ctx) ins(%x : tensor<2x8xf32>) outs(%e0 : tensor<2x8xf32>) : tensor<2x8xf32>
  %e1 = tensor.empty() : tensor<2x8xf32>
  %y = hip.mul(%ctx) ins(%x, %s : tensor<2x8xf32>, tensor<2x8xf32>) outs(%e1 : tensor<2x8xf32>) -> tensor<2x8xf32>
  return %y : tensor<2x8xf32>
}

// -----

// CHECK-LABEL: func.func @silu_commuted_feeds_add
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<4x16xf16>)
// CHECK-NOT: hip.sigmoid
// CHECK: %[[Y:.*]] = hip.swish(%[[CTX]]) ins(%[[X]] : tensor<4x16xf16>) outs(%{{.*}} : tensor<4x16xf16>) : tensor<4x16xf16>
// CHECK: hip.add(%[[CTX]]) ins(%[[Y]], %[[X]]
func.func @silu_commuted_feeds_add(%ctx: !hip.context, %x: tensor<4x16xf16>) -> tensor<4x16xf16> {
  %e0 = tensor.empty() : tensor<4x16xf16>
  %s = hip.sigmoid(%ctx) ins(%x : tensor<4x16xf16>) outs(%e0 : tensor<4x16xf16>) : tensor<4x16xf16>
  %e1 = tensor.empty() : tensor<4x16xf16>
  %y = hip.mul(%ctx) ins(%s, %x : tensor<4x16xf16>, tensor<4x16xf16>) outs(%e1 : tensor<4x16xf16>) -> tensor<4x16xf16>
  %e2 = tensor.empty() : tensor<4x16xf16>
  %z = hip.add(%ctx) ins(%y, %x : tensor<4x16xf16>, tensor<4x16xf16>) outs(%e2 : tensor<4x16xf16>) -> tensor<4x16xf16>
  return %z : tensor<4x16xf16>
}

// -----

// The gate of a gated activation: stage 1 leaves the SiLU so that SwiGLU can
// take the whole chain.
// CHECK-LABEL: func.func @silu_gate_is_left_to_swiglu
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[GATE:.*]]: tensor<8x16xf16>, %[[UP:.*]]: tensor<8x16xf16>)
// CHECK-NOT: hip.swish
// CHECK: hip.swiglu(%[[CTX]]) ins(%[[GATE]], %[[UP]] : tensor<8x16xf16>, tensor<8x16xf16>)
func.func @silu_gate_is_left_to_swiglu(%ctx: !hip.context, %gate: tensor<8x16xf16>,
                                       %up: tensor<8x16xf16>) -> tensor<8x16xf16> {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<8x16xf16>) outs(%e0 : tensor<8x16xf16>) : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<8x16xf16>, tensor<8x16xf16>) outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  %e2 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<8x16xf16>, tensor<8x16xf16>) outs(%e2 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y : tensor<8x16xf16>
}

// -----

// QuickGelu: x * sigmoid(1.702 * x).
// CHECK-LABEL: func.func @quick_gelu
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<3x5xf32>)
// CHECK-NOT: hip.sigmoid
// CHECK-NOT: hip.mul
// CHECK: hip.swish(%[[CTX]]) ins(%[[X]] : tensor<3x5xf32>) outs(%{{.*}} : tensor<3x5xf32>) {alpha = {{1\.70[0-9]*(e\+00)?}} : f64} : tensor<3x5xf32>
func.func @quick_gelu(%ctx: !hip.context, %x: tensor<3x5xf32>) -> tensor<3x5xf32> {
  %k = hip.constant {value = dense<1.702> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<3x5xf32>
  %a = hip.mul(%ctx) ins(%x, %k : tensor<3x5xf32>, tensor<f32>) outs(%e0 : tensor<3x5xf32>) -> tensor<3x5xf32>
  %e1 = tensor.empty() : tensor<3x5xf32>
  %s = hip.sigmoid(%ctx) ins(%a : tensor<3x5xf32>) outs(%e1 : tensor<3x5xf32>) : tensor<3x5xf32>
  %e2 = tensor.empty() : tensor<3x5xf32>
  %y = hip.mul(%ctx) ins(%x, %s : tensor<3x5xf32>, tensor<3x5xf32>) outs(%e2 : tensor<3x5xf32>) -> tensor<3x5xf32>
  return %y : tensor<3x5xf32>
}

// -----

// Swish with the constant first in every multiply. A Swish gate is not a
// SiLU, so it is fused even though its product feeds another multiply.
// CHECK-LABEL: func.func @swish_commuted_gate
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<6xbf16>, %[[UP:.*]]: tensor<6xbf16>)
// CHECK-NOT: hip.sigmoid
// CHECK: %[[S:.*]] = hip.swish(%[[CTX]]) ins(%[[X]] : tensor<6xbf16>) outs(%{{.*}} : tensor<6xbf16>) {alpha = 1.500000e+00 : f64} : tensor<6xbf16>
// CHECK: hip.mul(%[[CTX]]) ins(%[[S]], %[[UP]]
func.func @swish_commuted_gate(%ctx: !hip.context, %x: tensor<6xbf16>, %up: tensor<6xbf16>) -> tensor<6xbf16> {
  %k = hip.constant {value = dense<1.5> : tensor<bf16>} : tensor<bf16>
  %e0 = tensor.empty() : tensor<6xbf16>
  %a = hip.mul(%ctx) ins(%k, %x : tensor<bf16>, tensor<6xbf16>) outs(%e0 : tensor<6xbf16>) -> tensor<6xbf16>
  %e1 = tensor.empty() : tensor<6xbf16>
  %s = hip.sigmoid(%ctx) ins(%a : tensor<6xbf16>) outs(%e1 : tensor<6xbf16>) : tensor<6xbf16>
  %e2 = tensor.empty() : tensor<6xbf16>
  %g = hip.mul(%ctx) ins(%s, %x : tensor<6xbf16>, tensor<6xbf16>) outs(%e2 : tensor<6xbf16>) -> tensor<6xbf16>
  %e3 = tensor.empty() : tensor<6xbf16>
  %y = hip.mul(%ctx) ins(%g, %up : tensor<6xbf16>, tensor<6xbf16>) outs(%e3 : tensor<6xbf16>) -> tensor<6xbf16>
  return %y : tensor<6xbf16>
}

// -----

// The sigmoid reads another value.
// CHECK-LABEL: func.func @not_silu_other_operand
// CHECK-NOT: hip.swish
// CHECK: hip.sigmoid
// CHECK: hip.mul
func.func @not_silu_other_operand(%ctx: !hip.context, %x: tensor<8xf32>, %z: tensor<8xf32>) -> tensor<8xf32> {
  %e0 = tensor.empty() : tensor<8xf32>
  %s = hip.sigmoid(%ctx) ins(%z : tensor<8xf32>) outs(%e0 : tensor<8xf32>) : tensor<8xf32>
  %e1 = tensor.empty() : tensor<8xf32>
  %y = hip.mul(%ctx) ins(%x, %s : tensor<8xf32>, tensor<8xf32>) outs(%e1 : tensor<8xf32>) -> tensor<8xf32>
  return %y : tensor<8xf32>
}

// -----

// The sigmoid has another user.
// CHECK-LABEL: func.func @not_silu_shared_sigmoid
// CHECK-NOT: hip.swish
// CHECK: hip.sigmoid
func.func @not_silu_shared_sigmoid(%ctx: !hip.context, %x: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
  %e0 = tensor.empty() : tensor<8xf32>
  %s = hip.sigmoid(%ctx) ins(%x : tensor<8xf32>) outs(%e0 : tensor<8xf32>) : tensor<8xf32>
  %e1 = tensor.empty() : tensor<8xf32>
  %y = hip.mul(%ctx) ins(%x, %s : tensor<8xf32>, tensor<8xf32>) outs(%e1 : tensor<8xf32>) -> tensor<8xf32>
  return %y, %s : tensor<8xf32>, tensor<8xf32>
}

// -----

// The factor is a tensor, not a scalar constant.
// CHECK-LABEL: func.func @not_swish_tensor_factor
// CHECK-NOT: hip.swish
// CHECK: hip.sigmoid
func.func @not_swish_tensor_factor(%ctx: !hip.context, %x: tensor<8xf32>, %k: tensor<8xf32>) -> tensor<8xf32> {
  %e0 = tensor.empty() : tensor<8xf32>
  %a = hip.mul(%ctx) ins(%x, %k : tensor<8xf32>, tensor<8xf32>) outs(%e0 : tensor<8xf32>) -> tensor<8xf32>
  %e1 = tensor.empty() : tensor<8xf32>
  %s = hip.sigmoid(%ctx) ins(%a : tensor<8xf32>) outs(%e1 : tensor<8xf32>) : tensor<8xf32>
  %e2 = tensor.empty() : tensor<8xf32>
  %y = hip.mul(%ctx) ins(%x, %s : tensor<8xf32>, tensor<8xf32>) outs(%e2 : tensor<8xf32>) -> tensor<8xf32>
  return %y : tensor<8xf32>
}

// -----

// Quantized SiLU: x is dequantized once per consumer and the sigmoid goes
// through a requantization round trip. Only the dequantize of x and the
// quantize of the result remain.
// CHECK-LABEL: func.func @silu_qdq
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[XQ:.*]]: tensor<1x64xui16>)
// CHECK: %[[X:.*]] = hip.dequantize_linear(%[[CTX]]) ins(%[[XQ]]
// CHECK-NOT: hip.dequantize_linear
// CHECK-NOT: hip.sigmoid
// CHECK: %[[Y:.*]] = hip.swish(%[[CTX]]) ins(%[[X]] : tensor<1x64xf32>) outs(%{{.*}} : tensor<1x64xf32>) : tensor<1x64xf32>
// CHECK-NOT: hip.dequantize_linear
// CHECK: %[[Q:.*]] = hip.quantize_linear(%[[CTX]]) ins(%[[Y]]
// CHECK-NOT: hip.quantize_linear
// CHECK: return %[[Q]]
func.func @silu_qdq(%ctx: !hip.context, %xq: tensor<1x64xui16>) -> tensor<1x64xui16> {
  %xs = hip.constant {value = dense<1.0e-03> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %ss = hip.constant {value = dense<1.5e-05> : tensor<f32>} : tensor<f32>
  %sz = hip.constant {value = dense<0> : tensor<ui16>} : tensor<ui16>
  %ys = hip.constant {value = dense<2.0e-03> : tensor<f32>} : tensor<f32>
  %yz = hip.constant {value = dense<100> : tensor<ui16>} : tensor<ui16>
  %e0 = tensor.empty() : tensor<1x64xf32>
  %x0 = hip.dequantize_linear(%ctx) ins(%xq, %xs : tensor<1x64xui16>, tensor<f32>) zero_point(%xz : tensor<ui16>) outs(%e0 : tensor<1x64xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<1x64xf32>
  %e1 = tensor.empty() : tensor<1x64xf32>
  %s = hip.sigmoid(%ctx) ins(%x0 : tensor<1x64xf32>) outs(%e1 : tensor<1x64xf32>) : tensor<1x64xf32>
  %e2 = tensor.empty() : tensor<1x64xui16>
  %sq = hip.quantize_linear(%ctx) ins(%s, %ss : tensor<1x64xf32>, tensor<f32>) zero_point(%sz : tensor<ui16>) outs(%e2 : tensor<1x64xui16>) {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64, saturate = 1 : i64} : tensor<1x64xui16>
  %e3 = tensor.empty() : tensor<1x64xf32>
  %sd = hip.dequantize_linear(%ctx) ins(%sq, %ss : tensor<1x64xui16>, tensor<f32>) zero_point(%sz : tensor<ui16>) outs(%e3 : tensor<1x64xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<1x64xf32>
  %e4 = tensor.empty() : tensor<1x64xf32>
  %x1 = hip.dequantize_linear(%ctx) ins(%xq, %xs : tensor<1x64xui16>, tensor<f32>) zero_point(%xz : tensor<ui16>) outs(%e4 : tensor<1x64xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<1x64xf32>
  %e5 = tensor.empty() : tensor<1x64xf32>
  %y = hip.mul(%ctx) ins(%x1, %sd : tensor<1x64xf32>, tensor<1x64xf32>) outs(%e5 : tensor<1x64xf32>) -> tensor<1x64xf32>
  %e6 = tensor.empty() : tensor<1x64xui16>
  %yq = hip.quantize_linear(%ctx) ins(%y, %ys : tensor<1x64xf32>, tensor<f32>) zero_point(%yz : tensor<ui16>) outs(%e6 : tensor<1x64xui16>) {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64, saturate = 1 : i64} : tensor<1x64xui16>
  return %yq : tensor<1x64xui16>
}

// -----

// The sigmoid and the multiply dequantize one tensor with one zero point and
// scales 0.25 and 0.125: sigmoid(0.25 * (xq - z)) = sigmoid(2 * x1), so the
// chain is a Swish of x1 with alpha 2.
// CHECK-LABEL: func.func @swish_qdq_scale_ratio
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[XQ:.*]]: tensor<16xui8>)
// CHECK: %[[X:.*]] = hip.dequantize_linear(%[[CTX]]) ins(%[[XQ]], %{{.*}} : tensor<16xui8>, tensor<f32>)
// CHECK-NOT: hip.dequantize_linear
// CHECK-NOT: hip.sigmoid
// CHECK: hip.swish(%[[CTX]]) ins(%[[X]] : tensor<16xf32>) outs(%{{.*}} : tensor<16xf32>) {alpha = 2.000000e+00 : f64} : tensor<16xf32>
func.func @swish_qdq_scale_ratio(%ctx: !hip.context, %xq: tensor<16xui8>) -> tensor<16xf32> {
  %s_sig = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %s_mul = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %e0 = tensor.empty() : tensor<16xf32>
  %xs = hip.dequantize_linear(%ctx) ins(%xq, %s_sig : tensor<16xui8>, tensor<f32>) zero_point(%z : tensor<ui8>) outs(%e0 : tensor<16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<16xf32>
  %e1 = tensor.empty() : tensor<16xf32>
  %s = hip.sigmoid(%ctx) ins(%xs : tensor<16xf32>) outs(%e1 : tensor<16xf32>) : tensor<16xf32>
  %e2 = tensor.empty() : tensor<16xf32>
  %xm = hip.dequantize_linear(%ctx) ins(%xq, %s_mul : tensor<16xui8>, tensor<f32>) zero_point(%z : tensor<ui8>) outs(%e2 : tensor<16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<16xf32>
  %e3 = tensor.empty() : tensor<16xf32>
  %y = hip.mul(%ctx) ins(%xm, %s : tensor<16xf32>, tensor<16xf32>) outs(%e3 : tensor<16xf32>) -> tensor<16xf32>
  return %y : tensor<16xf32>
}

// -----

// Different zero points: the two dequantizes are not one tensor scaled.
// CHECK-LABEL: func.func @not_swish_qdq_zero_points
// CHECK-NOT: hip.swish
// CHECK: hip.sigmoid
func.func @not_swish_qdq_zero_points(%ctx: !hip.context, %xq: tensor<16xui8>) -> tensor<16xf32> {
  %s_sig = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %s_mul = hip.constant {value = dense<0.125> : tensor<f32>} : tensor<f32>
  %z0 = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %z1 = hip.constant {value = dense<120> : tensor<ui8>} : tensor<ui8>
  %e0 = tensor.empty() : tensor<16xf32>
  %xs = hip.dequantize_linear(%ctx) ins(%xq, %s_sig : tensor<16xui8>, tensor<f32>) zero_point(%z0 : tensor<ui8>) outs(%e0 : tensor<16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<16xf32>
  %e1 = tensor.empty() : tensor<16xf32>
  %s = hip.sigmoid(%ctx) ins(%xs : tensor<16xf32>) outs(%e1 : tensor<16xf32>) : tensor<16xf32>
  %e2 = tensor.empty() : tensor<16xf32>
  %xm = hip.dequantize_linear(%ctx) ins(%xq, %s_mul : tensor<16xui8>, tensor<f32>) zero_point(%z1 : tensor<ui8>) outs(%e2 : tensor<16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<16xf32>
  %e3 = tensor.empty() : tensor<16xf32>
  %y = hip.mul(%ctx) ins(%xm, %s : tensor<16xf32>, tensor<16xf32>) outs(%e3 : tensor<16xf32>) -> tensor<16xf32>
  return %y : tensor<16xf32>
}

// -----

// The quantize and the dequantize around the sigmoid use different scales, so
// the pair is a real requantization and is not looked through.
// CHECK-LABEL: func.func @not_silu_qdq_requantized
// CHECK-NOT: hip.swish
// CHECK: hip.mul
func.func @not_silu_qdq_requantized(%ctx: !hip.context, %x: tensor<32xf32>) -> tensor<32xf32> {
  %s1 = hip.constant {value = dense<1.5e-05> : tensor<f32>} : tensor<f32>
  %s2 = hip.constant {value = dense<3.0e-05> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<0> : tensor<ui16>} : tensor<ui16>
  %e1 = tensor.empty() : tensor<32xf32>
  %s = hip.sigmoid(%ctx) ins(%x : tensor<32xf32>) outs(%e1 : tensor<32xf32>) : tensor<32xf32>
  %e2 = tensor.empty() : tensor<32xui16>
  %sq = hip.quantize_linear(%ctx) ins(%s, %s1 : tensor<32xf32>, tensor<f32>) zero_point(%z : tensor<ui16>) outs(%e2 : tensor<32xui16>) {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64, saturate = 1 : i64} : tensor<32xui16>
  %e3 = tensor.empty() : tensor<32xf32>
  %sd = hip.dequantize_linear(%ctx) ins(%sq, %s2 : tensor<32xui16>, tensor<f32>) zero_point(%z : tensor<ui16>) outs(%e3 : tensor<32xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<32xf32>
  %e4 = tensor.empty() : tensor<32xf32>
  %y = hip.mul(%ctx) ins(%x, %sd : tensor<32xf32>, tensor<32xf32>) outs(%e4 : tensor<32xf32>) -> tensor<32xf32>
  return %y : tensor<32xf32>
}
