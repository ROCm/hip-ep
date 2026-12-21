// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-inline-rocmlir-attention puts the ops of a hip.rocmlir_attention back in
// place of the region. The result of the region is the value its body yields,
// read after the block arguments became the inputs.

// RUN: hip-mlir-opt --split-input-file --hip-inline-rocmlir-attention %s \
// RUN:   | FileCheck %s

// A body that yields one of its block arguments: the result is that input.

// CHECK-LABEL: func.func @yields_an_input(
// CHECK-SAME: %[[CTX:[a-z0-9]+]]: !hip.context, %[[X:[a-z0-9]+]]: tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK-NOT: hip.yield
// CHECK: return %[[X]] : tensor<2x4x16x8xf16>
func.func @yields_an_input(%ctx: !hip.context, %x: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %r = hip.rocmlir_attention(%ctx) ins(%x : tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  ^bb0(%c: !hip.context, %a: tensor<2x4x16x8xf16>):
    hip.yield %a : tensor<2x4x16x8xf16>
  }
  return %r : tensor<2x4x16x8xf16>
}

// -----

// A body that yields the result of an op: the op reads the input, and its
// result takes the place of the region.

// CHECK-LABEL: func.func @yields_an_op(
// CHECK-SAME: %[[CTX:[a-z0-9]+]]: !hip.context, %[[X:[a-z0-9]+]]: tensor<2x4x16x16xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: %[[P:.*]] = hip.miopen.softmax(%[[CTX]]) ins(%[[X]] : tensor<2x4x16x16xf16>)
// CHECK-NOT: hip.yield
// CHECK: return %[[P]] : tensor<2x4x16x16xf16>
func.func @yields_an_op(%ctx: !hip.context, %x: tensor<2x4x16x16xf16>)
    -> tensor<2x4x16x16xf16> {
  %r = hip.rocmlir_attention(%ctx) ins(%x : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16> {
  ^bb0(%c: !hip.context, %a: tensor<2x4x16x16xf16>):
    %e = tensor.empty() : tensor<2x4x16x16xf16>
    %p = hip.miopen.softmax(%c) ins(%a : tensor<2x4x16x16xf16>)
        outs(%e : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
    hip.yield %p : tensor<2x4x16x16xf16>
  }
  return %r : tensor<2x4x16x16xf16>
}
