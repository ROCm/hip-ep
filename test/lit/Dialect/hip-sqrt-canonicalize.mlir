// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// hip.sqrt of a hip.reduce_sum of a square becomes one hip.reduce_l2
// (lib/Dialect/Hip/IR/HipSqrtCanonicalize.cpp). Each KEEP case below differs from
// a rewritten one in the single fact that makes the chain something else, or
// that leaves an op of the chain needed.

// CHECK-LABEL: func.func @norm_keepdims
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<8x512xf16>, %[[AXES:[^:, ]+]]: tensor<1xi64>)
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.reduce_sum
// CHECK-NOT: hip.sqrt
// CHECK: %[[E:.*]] = tensor.empty() : tensor<8x1xf16>
// CHECK: %[[Y:.*]] = hip.reduce_l2(%[[CTX]]) ins(%[[X]], %[[AXES]] : tensor<8x512xf16>, tensor<1xi64>) outs(%[[E]] : tensor<8x1xf16>) {reduced_axes = array<i64: 1>} : tensor<8x1xf16>
// CHECK: return %[[Y]]
func.func @norm_keepdims(%ctx: !hip.context, %x: tensor<8x512xf16>,
    %axes: tensor<1xi64>) -> tensor<8x1xf16> {
  %e0 = tensor.empty() : tensor<8x512xf16>
  %q = hip.mul(%ctx) ins(%x, %x : tensor<8x512xf16>, tensor<8x512xf16>)
      outs(%e0 : tensor<8x512xf16>) -> tensor<8x512xf16>
  %e1 = tensor.empty() : tensor<8x1xf16>
  %s = hip.reduce_sum(%ctx) ins(%q, %axes : tensor<8x512xf16>, tensor<1xi64>)
      outs(%e1 : tensor<8x1xf16>) {reduced_axes = array<i64: 1>} : tensor<8x1xf16>
  %e2 = tensor.empty() : tensor<8x1xf16>
  %y = hip.sqrt(%ctx) ins(%s : tensor<8x1xf16>) outs(%e2 : tensor<8x1xf16>)
      : tensor<8x1xf16>
  return %y : tensor<8x1xf16>
}

// The sum's attributes carry over: no keepdims, and axes read at run time.
// CHECK-LABEL: func.func @norm_no_keepdims_runtime_axes
// CHECK-NOT: hip.sqrt
// CHECK: hip.reduce_l2(%{{.*}}) ins(%{{.*}} : tensor<8x512xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<8xf32>) {keepdims = 0 : i64} : tensor<8xf32>
func.func @norm_no_keepdims_runtime_axes(%ctx: !hip.context,
    %x: tensor<8x512xf32>, %axes: tensor<1xi64>) -> tensor<8xf32> {
  %e0 = tensor.empty() : tensor<8x512xf32>
  %q = hip.mul(%ctx) ins(%x, %x : tensor<8x512xf32>, tensor<8x512xf32>)
      outs(%e0 : tensor<8x512xf32>) -> tensor<8x512xf32>
  %e1 = tensor.empty() : tensor<8xf32>
  %s = hip.reduce_sum(%ctx) ins(%q, %axes : tensor<8x512xf32>, tensor<1xi64>)
      outs(%e1 : tensor<8xf32>) {keepdims = 0 : i64} : tensor<8xf32>
  %e2 = tensor.empty() : tensor<8xf32>
  %y = hip.sqrt(%ctx) ins(%s : tensor<8xf32>) outs(%e2 : tensor<8xf32>)
      : tensor<8xf32>
  return %y : tensor<8xf32>
}

// KEEP: a product of two different tensors is not a square.
// CHECK-LABEL: func.func @product_of_two_tensors
// CHECK: hip.mul
// CHECK: hip.reduce_sum
// CHECK: hip.sqrt
func.func @product_of_two_tensors(%ctx: !hip.context, %x: tensor<8x512xf32>,
    %z: tensor<8x512xf32>, %axes: tensor<1xi64>) -> tensor<8x1xf32> {
  %e0 = tensor.empty() : tensor<8x512xf32>
  %q = hip.mul(%ctx) ins(%x, %z : tensor<8x512xf32>, tensor<8x512xf32>)
      outs(%e0 : tensor<8x512xf32>) -> tensor<8x512xf32>
  %e1 = tensor.empty() : tensor<8x1xf32>
  %s = hip.reduce_sum(%ctx) ins(%q, %axes : tensor<8x512xf32>, tensor<1xi64>)
      outs(%e1 : tensor<8x1xf32>) {reduced_axes = array<i64: 1>} : tensor<8x1xf32>
  %e2 = tensor.empty() : tensor<8x1xf32>
  %y = hip.sqrt(%ctx) ins(%s : tensor<8x1xf32>) outs(%e2 : tensor<8x1xf32>)
      : tensor<8x1xf32>
  return %y : tensor<8x1xf32>
}

// KEEP: the sum of squares has another reader, so it runs either way.
// CHECK-LABEL: func.func @sum_has_another_reader
// CHECK: hip.reduce_sum
// CHECK: hip.sqrt
func.func @sum_has_another_reader(%ctx: !hip.context, %x: tensor<8x512xf32>,
    %axes: tensor<1xi64>) -> (tensor<8x1xf32>, tensor<8x1xf32>) {
  %e0 = tensor.empty() : tensor<8x512xf32>
  %q = hip.mul(%ctx) ins(%x, %x : tensor<8x512xf32>, tensor<8x512xf32>)
      outs(%e0 : tensor<8x512xf32>) -> tensor<8x512xf32>
  %e1 = tensor.empty() : tensor<8x1xf32>
  %s = hip.reduce_sum(%ctx) ins(%q, %axes : tensor<8x512xf32>, tensor<1xi64>)
      outs(%e1 : tensor<8x1xf32>) {reduced_axes = array<i64: 1>} : tensor<8x1xf32>
  %e2 = tensor.empty() : tensor<8x1xf32>
  %y = hip.sqrt(%ctx) ins(%s : tensor<8x1xf32>) outs(%e2 : tensor<8x1xf32>)
      : tensor<8x1xf32>
  return %y, %s : tensor<8x1xf32>, tensor<8x1xf32>
}

// KEEP: the square has another reader.
// CHECK-LABEL: func.func @square_has_another_reader
// CHECK: hip.mul
// CHECK: hip.sqrt
func.func @square_has_another_reader(%ctx: !hip.context, %x: tensor<8x512xf32>,
    %axes: tensor<1xi64>) -> (tensor<8x1xf32>, tensor<8x512xf32>) {
  %e0 = tensor.empty() : tensor<8x512xf32>
  %q = hip.mul(%ctx) ins(%x, %x : tensor<8x512xf32>, tensor<8x512xf32>)
      outs(%e0 : tensor<8x512xf32>) -> tensor<8x512xf32>
  %e1 = tensor.empty() : tensor<8x1xf32>
  %s = hip.reduce_sum(%ctx) ins(%q, %axes : tensor<8x512xf32>, tensor<1xi64>)
      outs(%e1 : tensor<8x1xf32>) {reduced_axes = array<i64: 1>} : tensor<8x1xf32>
  %e2 = tensor.empty() : tensor<8x1xf32>
  %y = hip.sqrt(%ctx) ins(%s : tensor<8x1xf32>) outs(%e2 : tensor<8x1xf32>)
      : tensor<8x1xf32>
  return %y, %q : tensor<8x1xf32>, tensor<8x512xf32>
}

// KEEP: hip.reduce_l2 has no f64 kernel.
// CHECK-LABEL: func.func @f64
// CHECK: hip.sqrt
func.func @f64(%ctx: !hip.context, %x: tensor<8x512xf64>,
    %axes: tensor<1xi64>) -> tensor<8x1xf64> {
  %e0 = tensor.empty() : tensor<8x512xf64>
  %q = hip.mul(%ctx) ins(%x, %x : tensor<8x512xf64>, tensor<8x512xf64>)
      outs(%e0 : tensor<8x512xf64>) -> tensor<8x512xf64>
  %e1 = tensor.empty() : tensor<8x1xf64>
  %s = hip.reduce_sum(%ctx) ins(%q, %axes : tensor<8x512xf64>, tensor<1xi64>)
      outs(%e1 : tensor<8x1xf64>) {reduced_axes = array<i64: 1>} : tensor<8x1xf64>
  %e2 = tensor.empty() : tensor<8x1xf64>
  %y = hip.sqrt(%ctx) ins(%s : tensor<8x1xf64>) outs(%e2 : tensor<8x1xf64>)
      : tensor<8x1xf64>
  return %y : tensor<8x1xf64>
}

// KEEP: with noop_with_empty_axes and axes not known to be non-empty, the sum
// may be a copy and the chain |x|, where ReduceL2 would return x.
// CHECK-LABEL: func.func @sum_may_be_a_copy
// CHECK: hip.sqrt
func.func @sum_may_be_a_copy(%ctx: !hip.context, %x: tensor<8x512xf32>,
    %axes: tensor<?xi64>, %e1: tensor<?x?xf32>, %e2: tensor<?x?xf32>)
    -> tensor<?x?xf32> {
  %e0 = tensor.empty() : tensor<8x512xf32>
  %q = hip.mul(%ctx) ins(%x, %x : tensor<8x512xf32>, tensor<8x512xf32>)
      outs(%e0 : tensor<8x512xf32>) -> tensor<8x512xf32>
  %s = hip.reduce_sum(%ctx) ins(%q, %axes : tensor<8x512xf32>, tensor<?xi64>)
      outs(%e1 : tensor<?x?xf32>) {noop_with_empty_axes = 1 : i64}
      : tensor<?x?xf32>
  %y = hip.sqrt(%ctx) ins(%s : tensor<?x?xf32>) outs(%e2 : tensor<?x?xf32>)
      : tensor<?x?xf32>
  return %y : tensor<?x?xf32>
}

// KEEP: a root of something else.
// CHECK-LABEL: func.func @plain_sqrt
// CHECK: hip.sqrt
func.func @plain_sqrt(%ctx: !hip.context, %x: tensor<8x512xf32>)
    -> tensor<8x512xf32> {
  %e = tensor.empty() : tensor<8x512xf32>
  %y = hip.sqrt(%ctx) ins(%x : tensor<8x512xf32>) outs(%e : tensor<8x512xf32>)
      : tensor<8x512xf32>
  return %y : tensor<8x512xf32>
}
