// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --pass-pipeline="builtin.module(func.func(hip-fold-identity-elementwise))" --split-input-file %s | FileCheck %s

// An add of a splat zero, a sub of a splat zero, and a mul or div by a splat
// one return their other operand, so hip-fold-identity-elementwise drops them
// and any constant they leave unused. The baddbmm-style score add below is the
// case that motivated this: the zero tensor is as large as the scores and would
// otherwise be materialised.

// CHECK-LABEL: func.func @scores_plus_zero_tensor
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x64x64xf32>)
// CHECK-NOT: tensor<1x64x64xf32>} : tensor<1x64x64xf32>
// CHECK: %[[S:.*]] = hip.mul(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<1x64x64xf32>, tensor<f32>)
// CHECK-NOT: hip.add
// CHECK: hip.miopen.softmax(%[[CTX]]) ins(%[[S]] : tensor<1x64x64xf32>)
func.func @scores_plus_zero_tensor(%ctx: !hip.context, %x: tensor<1x64x64xf32>) -> tensor<1x64x64xf32> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %zeros = hip.constant {value = dense<0.000000e+00> : tensor<1x64x64xf32>} : tensor<1x64x64xf32>
  %e0 = tensor.empty() : tensor<1x64x64xf32>
  %s = hip.mul(%ctx) ins(%x, %scale : tensor<1x64x64xf32>, tensor<f32>)
       outs(%e0 : tensor<1x64x64xf32>) -> tensor<1x64x64xf32>
  %e1 = tensor.empty() : tensor<1x64x64xf32>
  %a = hip.add(%ctx) ins(%s, %zeros : tensor<1x64x64xf32>, tensor<1x64x64xf32>)
       outs(%e1 : tensor<1x64x64xf32>) -> tensor<1x64x64xf32>
  %e2 = tensor.empty() : tensor<1x64x64xf32>
  %p = hip.miopen.softmax(%ctx) ins(%a : tensor<1x64x64xf32>)
       outs(%e2 : tensor<1x64x64xf32>) -> tensor<1x64x64xf32>
  return %p : tensor<1x64x64xf32>
}

// -----

// The zero may sit on either side of an add, and negative zero counts.

// CHECK-LABEL: func.func @zero_on_the_left
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<4x8xf16>)
// CHECK-NOT: hip.add
// CHECK: return %[[X]]
func.func @zero_on_the_left(%ctx: !hip.context, %x: tensor<4x8xf16>) -> tensor<4x8xf16> {
  %zero = hip.constant {value = dense<-0.000000e+00> : tensor<f16>} : tensor<f16>
  %e = tensor.empty() : tensor<4x8xf16>
  %a = hip.add(%ctx) ins(%zero, %x : tensor<f16>, tensor<4x8xf16>)
       outs(%e : tensor<4x8xf16>) -> tensor<4x8xf16>
  return %a : tensor<4x8xf16>
}

// -----

// CHECK-LABEL: func.func @sub_mul_div_identities
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x8xf32>, %[[I:.*]]: tensor<?x8xi64>)
// CHECK-NOT: hip.sub
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.div
// CHECK: return %[[X]], %[[I]]
func.func @sub_mul_div_identities(%ctx: !hip.context, %x: tensor<?x8xf32>, %i: tensor<?x8xi64>)
    -> (tensor<?x8xf32>, tensor<?x8xi64>) {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %x, %c0 : tensor<?x8xf32>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<1x8xf32>} : tensor<1x8xf32>
  %one = hip.constant {value = dense<1.000000e+00> : tensor<8xf32>} : tensor<8xf32>
  %ione = hip.constant {value = dense<1> : tensor<i64>} : tensor<i64>
  %e0 = tensor.empty(%n) : tensor<?x8xf32>
  %s = hip.sub(%ctx) ins(%x, %zero : tensor<?x8xf32>, tensor<1x8xf32>)
       outs(%e0 : tensor<?x8xf32>) : tensor<?x8xf32>
  %e1 = tensor.empty(%n) : tensor<?x8xf32>
  %m = hip.mul(%ctx) ins(%one, %s : tensor<8xf32>, tensor<?x8xf32>)
       outs(%e1 : tensor<?x8xf32>) -> tensor<?x8xf32>
  %e2 = tensor.empty(%n) : tensor<?x8xf32>
  %d = hip.div(%ctx) ins(%m, %one : tensor<?x8xf32>, tensor<8xf32>)
       outs(%e2 : tensor<?x8xf32>) : tensor<?x8xf32>
  %e3 = tensor.empty(%n) : tensor<?x8xi64>
  %mi = hip.mul(%ctx) ins(%i, %ione : tensor<?x8xi64>, tensor<i64>)
       outs(%e3 : tensor<?x8xi64>) -> tensor<?x8xi64>
  return %d, %mi : tensor<?x8xf32>, tensor<?x8xi64>
}

// -----

// Ops that would not return their operand unchanged stay: the constant
// broadcasts the operand to a larger shape, the zero is on the left of a sub,
// the one is on the left of a div, the splat is not an identity, and the
// operand meets a full constant on a dynamic axis it may broadcast along.

// CHECK-LABEL: func.func @not_identities
// CHECK: hip.add
// CHECK: hip.sub
// CHECK: hip.div
// CHECK: hip.mul
// CHECK: hip.add
func.func @not_identities(%ctx: !hip.context, %x: tensor<1x8xf32>, %y: tensor<?x8xf32>)
    -> (tensor<4x8xf32>, tensor<1x8xf32>, tensor<1x8xf32>, tensor<1x8xf32>, tensor<4x8xf32>) {
  %zeros = hip.constant {value = dense<0.000000e+00> : tensor<4x8xf32>} : tensor<4x8xf32>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
  %two = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<4x8xf32>
  %a = hip.add(%ctx) ins(%x, %zeros : tensor<1x8xf32>, tensor<4x8xf32>)
       outs(%e0 : tensor<4x8xf32>) -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<1x8xf32>
  %s = hip.sub(%ctx) ins(%zero, %x : tensor<f32>, tensor<1x8xf32>)
       outs(%e1 : tensor<1x8xf32>) : tensor<1x8xf32>
  %e2 = tensor.empty() : tensor<1x8xf32>
  %d = hip.div(%ctx) ins(%one, %x : tensor<f32>, tensor<1x8xf32>)
       outs(%e2 : tensor<1x8xf32>) : tensor<1x8xf32>
  %e3 = tensor.empty() : tensor<1x8xf32>
  %m = hip.mul(%ctx) ins(%x, %two : tensor<1x8xf32>, tensor<f32>)
       outs(%e3 : tensor<1x8xf32>) -> tensor<1x8xf32>
  %e4 = tensor.empty() : tensor<4x8xf32>
  %b = hip.add(%ctx) ins(%y, %zeros : tensor<?x8xf32>, tensor<4x8xf32>)
       outs(%e4 : tensor<4x8xf32>) -> tensor<4x8xf32>
  return %a, %s, %d, %m, %b : tensor<4x8xf32>, tensor<1x8xf32>, tensor<1x8xf32>, tensor<1x8xf32>, tensor<4x8xf32>
}

// -----

// A memory_address carrier is only read with read-memory-constants, which
// textual pipelines never set: this address is not mapped.

// CHECK-LABEL: func.func @memory_constant_unread
// CHECK: hip.constant {memory_address = 4096 : i64, size = 1024 : i64}
// CHECK: hip.add
func.func @memory_constant_unread(%ctx: !hip.context, %x: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %zeros = hip.constant {memory_address = 4096 : i64, size = 1024 : i64} : tensor<16x16xf32>
  %e = tensor.empty() : tensor<16x16xf32>
  %a = hip.add(%ctx) ins(%x, %zeros : tensor<16x16xf32>, tensor<16x16xf32>)
       outs(%e : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %a : tensor<16x16xf32>
}