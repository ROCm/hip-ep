// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// --hip-merge-sibling-matmuls folds a member's own multiply, divide or negate
// by a scalar constant into that member's rows of the merged weights (and
// bias), so that no such op is left on its slice. The ops that every member
// applies the same way still run on the merged result. A scale after a shared
// op that is not a scale does not fold. The results are graph outputs here,
// so the reader gate is off.
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-merge-sibling-matmuls=require-kernel-readers=false | FileCheck %s

// Q, K and V projections; Q is scaled by 0.5. The scale is in Q's column of the
// merged weight, and K's and V's columns are unchanged.
// CHECK-LABEL: func.func @fold_mul
// CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}5.000000e-01, 3.000000e+00, 4.000000e+00, 7.000000e+00, 8.000000e+00], [1.000000e+00, 5.000000e+00, 6.000000e+00, 9.000000e+00, 1.000000e+01]]> : tensor<2x5xf32>}
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[W]] : tensor<1x4x2xf32>, tensor<2x5xf32>)
// CHECK-NOT:     hip.mul
// CHECK:         %[[Q:.*]] = tensor.extract_slice %[[M]][0, 0, 0] [1, 4, 1]
// CHECK:         %[[K:.*]] = tensor.extract_slice %[[M]][0, 0, 1] [1, 4, 2]
// CHECK:         %[[V:.*]] = tensor.extract_slice %[[M]][0, 0, 3] [1, 4, 2]
// CHECK-NOT:     hip.mul
// CHECK:         return %[[Q]], %[[K]], %[[V]]
func.func @fold_mul(%ctx: !hip.context, %x: tensor<1x4x2xf32>)
    -> (tensor<1x4x1xf32>, tensor<1x4x2xf32>, tensor<1x4x2xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0, 4.0], [5.0, 6.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
  %wv = hip.constant {value = dense<[[7.0, 8.0], [9.0, 10.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
  %c = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<1x4x1xf32>
  %ek = tensor.empty() : tensor<1x4x2xf32>
  %ev = tensor.empty() : tensor<1x4x2xf32>
  %es = tensor.empty() : tensor<1x4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<1x4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<1x4x1xf32>) : tensor<1x4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<1x4x2xf32>, tensor<2x2xf32>) outs(%ek : tensor<1x4x2xf32>) : tensor<1x4x2xf32>
  %v = hip.matmul(%ctx) ins(%x, %wv : tensor<1x4x2xf32>, tensor<2x2xf32>) outs(%ev : tensor<1x4x2xf32>) : tensor<1x4x2xf32>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<1x4x1xf32>, tensor<f32>) outs(%es : tensor<1x4x1xf32>) -> tensor<1x4x1xf32>
  return %qs, %k, %v : tensor<1x4x1xf32>, tensor<1x4x2xf32>, tensor<1x4x2xf32>
}

// -----

// The scalar may be either operand of the multiply.
// CHECK-LABEL: func.func @fold_mul_scalar_first
// CHECK:         hip.constant {value = dense<{{\[\[}}5.000000e-01, 3.000000e+00], [1.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK-NOT:     hip.mul
func.func @fold_mul_scalar_first(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %qs = hip.mul(%ctx) ins(%c, %q : tensor<f32>, tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  return %qs, %k : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// A divide by a constant divides Q's weights.
// CHECK-LABEL: func.func @fold_div
// CHECK:         hip.constant {value = dense<{{\[\[}}2.500000e-01, 3.000000e+00], [5.000000e-01, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK-NOT:     hip.div
func.func @fold_div(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<4.0> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %qs = hip.div(%ctx) ins(%q, %c : tensor<4x1xf32>, tensor<f32>) outs(%es : tensor<4x1xf32>) : tensor<4x1xf32>
  return %qs, %k : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// A divide is folded by dividing each weight, which rounds once, and not by
// multiplying it by a rounded reciprocal: 1 / 3 and 2 / 3 are the f32 values
// nearest to the quotients.
// CHECK-LABEL: func.func @fold_div_inexact
// CHECK:         hip.constant {value = dense<{{\[\[}}0.333333343, 3.000000e+00], [0.666666686, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK-NOT:     hip.div
func.func @fold_div_inexact(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<3.0> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %qs = hip.div(%ctx) ins(%q, %c : tensor<4x1xf32>, tensor<f32>) outs(%es : tensor<4x1xf32>) : tensor<4x1xf32>
  return %qs, %k : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// A negate negates the member's weights.
// CHECK-LABEL: func.func @fold_neg
// CHECK:         hip.constant {value = dense<{{\[\[}}1.000000e+00, -3.000000e+00], [2.000000e+00, -4.000000e+00]]> : tensor<2x2xf32>}
// CHECK-NOT:     hip.neg
func.func @fold_neg(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %en = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %kn = hip.neg(%ctx) ins(%k : tensor<4x1xf32>) outs(%en : tensor<4x1xf32>) : tensor<4x1xf32>
  return %q, %kn : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// A gemm's bias is scaled with its weights.
// CHECK-LABEL: func.func @fold_gemm_bias
// CHECK:         hip.constant {value = dense<{{\[\[}}5.000000e-01, 3.000000e+00, 4.000000e+00], [1.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x3xf32>}
// CHECK:         hip.constant {value = dense<[5.000000e+00, 2.000000e+01, 3.000000e+01]> : tensor<3xf32>}
// CHECK:         hip.gemm
// CHECK-NOT:     hip.mul
func.func @fold_gemm_bias(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x2xf32>) {
  %wa = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wb = hip.constant {value = dense<[[3.0, 4.0], [5.0, 6.0]]> : tensor<2x2xf32>} : tensor<2x2xf32>
  %ba = hip.constant {value = dense<[10.0]> : tensor<1xf32>} : tensor<1xf32>
  %bb = hip.constant {value = dense<[20.0, 30.0]> : tensor<2xf32>} : tensor<2xf32>
  %c = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %ea = tensor.empty() : tensor<4x1xf32>
  %eb = tensor.empty() : tensor<4x2xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %a = hip.gemm(%ctx) ins(%x, %wa, %ba : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%ea : tensor<4x1xf32>) : tensor<4x1xf32>
  %b = hip.gemm(%ctx) ins(%x, %wb, %bb : tensor<4x2xf32>, tensor<2x2xf32>, tensor<2xf32>) outs(%eb : tensor<4x2xf32>) : tensor<4x2xf32>
  %as = hip.mul(%ctx) ins(%a, %c : tensor<4x1xf32>, tensor<f32>) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  return %as, %b : tensor<4x1xf32>, tensor<4x2xf32>
}

// -----

// A transposed weight [N, K] scales the member's rows.
// CHECK-LABEL: func.func @fold_transposed
// CHECK:         hip.constant {value = dense<{{\[\[}}-1.000000e+00, -2.000000e+00], [3.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK-NOT:     hip.neg
func.func @fold_transposed(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0, 2.0]]> : tensor<1x2xf32>} : tensor<1x2xf32>
  %wk = hip.constant {value = dense<[[3.0, 4.0]]> : tensor<1x2xf32>} : tensor<1x2xf32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %en = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<1x2xf32>) outs(%eq : tensor<4x1xf32>) {transB = 1 : i64} : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<1x2xf32>) outs(%ek : tensor<4x1xf32>) {transB = 1 : i64} : tensor<4x1xf32>
  %qn = hip.neg(%ctx) ins(%q : tensor<4x1xf32>) outs(%en : tensor<4x1xf32>) : tensor<4x1xf32>
  return %qn, %k : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// Convolutions: the member's output channels of the filter, and its bias,
// are scaled.
// CHECK-LABEL: func.func @fold_conv
// CHECK:         hip.constant {value = dense<{{\[\[\[\[}}1.000000e+00]], {{\[\[}}2.000000e+00]]], {{\[\[\[}}1.500000e+00]], {{\[\[}}2.000000e+00]]], {{\[\[\[}}2.500000e+00]], {{\[\[}}3.000000e+00]]]]> : tensor<3x2x1x1xf32>}
// CHECK:         hip.constant {value = dense<[1.000000e+01, 1.000000e+01, 1.500000e+01]> : tensor<3xf32>}
// CHECK:         hip.conv
// CHECK-NOT:     hip.mul
func.func @fold_conv(%ctx: !hip.context, %x: tensor<1x2x2x2xf32>)
    -> (tensor<1x1x2x2xf32>, tensor<1x2x2x2xf32>) {
  %wa = hip.constant {value = dense<[[[[1.0]], [[2.0]]]]> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %wb = hip.constant {value = dense<[[[[3.0]], [[4.0]]], [[[5.0]], [[6.0]]]]> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
  %ba = hip.constant {value = dense<[10.0]> : tensor<1xf32>} : tensor<1xf32>
  %bb = hip.constant {value = dense<[20.0, 30.0]> : tensor<2xf32>} : tensor<2xf32>
  %c = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %ea = tensor.empty() : tensor<1x1x2x2xf32>
  %eb = tensor.empty() : tensor<1x2x2x2xf32>
  %es = tensor.empty() : tensor<1x2x2x2xf32>
  %a = hip.conv(%ctx) ins(%x, %wa, %ba : tensor<1x2x2x2xf32>, tensor<1x2x1x1xf32>, tensor<1xf32>) outs(%ea : tensor<1x1x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x2x2xf32>
  %b = hip.conv(%ctx) ins(%x, %wb, %bb : tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>, tensor<2xf32>) outs(%eb : tensor<1x2x2x2xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x2x2xf32>
  %bs = hip.mul(%ctx) ins(%b, %c : tensor<1x2x2x2xf32>, tensor<f32>) outs(%es : tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
  return %a, %bs : tensor<1x1x2x2xf32>, tensor<1x2x2x2xf32>
}

// -----

// Two members with different scales: each scale goes into its own column.
// CHECK-LABEL: func.func @fold_two_scales
// CHECK:         hip.constant {value = dense<{{\[\[}}5.000000e-01, 7.500000e-01, 5.000000e+00], [1.000000e+00, 1.000000e+00, 6.000000e+00]]> : tensor<2x3xf32>}
// CHECK-NOT:     hip.mul
// CHECK-NOT:     hip.div
func.func @fold_two_scales(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wv = hip.constant {value = dense<[[5.0], [6.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %c2 = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %c3 = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %ev = tensor.empty() : tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %v = hip.matmul(%ctx) ins(%x, %wv : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ev : tensor<4x1xf32>) : tensor<4x1xf32>
  %qs = hip.mul(%ctx) ins(%q, %c2 : tensor<4x1xf32>, tensor<f32>) outs(%e0 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %ks = hip.mul(%ctx) ins(%k, %c3 : tensor<4x1xf32>, tensor<f32>) outs(%e1 : tensor<4x1xf32>) -> tensor<4x1xf32>
  return %qs, %ks, %v : tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// A run of scale ops folds as a whole (here 0.5 * -x); the add of a constant
// after it is no scale and stays on the slice.
// CHECK-LABEL: func.func @fold_run_then_stop
// CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}-5.000000e-01, 3.000000e+00], [-1.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[W]]
// CHECK-NOT:     hip.mul
// CHECK-NOT:     hip.neg
// CHECK:         %[[Q:.*]] = tensor.extract_slice %[[M]][0, 0] [4, 1]
// CHECK:         %[[K:.*]] = tensor.extract_slice %[[M]][0, 1] [4, 1]
// CHECK:         %[[A:.*]] = hip.add(%arg0) ins(%[[Q]], %{{.*}} : tensor<4x1xf32>, tensor<f32>)
// CHECK:         return %[[A]], %[[K]]
func.func @fold_run_then_stop(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf32>, tensor<f32>) outs(%e0 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %qn = hip.neg(%ctx) ins(%qs : tensor<4x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %qa = hip.add(%ctx) ins(%qn, %one : tensor<4x1xf32>, tensor<f32>) outs(%e2 : tensor<4x1xf32>) -> tensor<4x1xf32>
  return %qa, %k : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// A member's scale before a Relu that every member applies folds; the Relu
// then is shared and runs once on the merged result.
// CHECK-LABEL: func.func @fold_before_shared_relu
// CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}5.000000e-01, 3.000000e+00], [1.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[W]]
// CHECK:         %[[R:.*]] = hip.max(%arg0) ins(%[[M]], %{{.*}} : tensor<4x2xf32>, tensor<f32>)
// CHECK:         %[[Q:.*]] = tensor.extract_slice %[[R]][0, 0] [4, 1]
// CHECK:         %[[K:.*]] = tensor.extract_slice %[[R]][0, 1] [4, 1]
// CHECK-NOT:     hip.max
// CHECK-NOT:     hip.mul
// CHECK:         return %[[Q]], %[[K]]
func.func @fold_before_shared_relu(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %z0 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %z1 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf32>, tensor<f32>) outs(%e0 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %qr = hip.max(%ctx) ins(%qs, %z0 : tensor<4x1xf32>, tensor<f32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %kr = hip.max(%ctx) ins(%k, %z1 : tensor<4x1xf32>, tensor<f32>) outs(%e2 : tensor<4x1xf32>) : tensor<4x1xf32>
  return %qr, %kr : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// Must not fold: the scale comes after a Relu that every member applies on
// the merged result, and 2 * relu(y) is not relu applied to a scaled column in
// general. The weights are unchanged and the multiply stays on the slice.
// CHECK-LABEL: func.func @keep_after_shared_relu
// CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}1.000000e+00, 3.000000e+00], [2.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[W]]
// CHECK:         %[[R:.*]] = hip.max(%arg0) ins(%[[M]],
// CHECK:         %[[Q:.*]] = tensor.extract_slice %[[R]][0, 0] [4, 1]
// CHECK:         hip.mul(%arg0) ins(%[[Q]], %{{.*}} : tensor<4x1xf32>, tensor<f32>)
func.func @keep_after_shared_relu(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<2.0> : tensor<f32>} : tensor<f32>
  %z0 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %z1 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %qr = hip.max(%ctx) ins(%q, %z0 : tensor<4x1xf32>, tensor<f32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %qs = hip.mul(%ctx) ins(%qr, %c : tensor<4x1xf32>, tensor<f32>) outs(%e0 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %kr = hip.max(%ctx) ins(%k, %z1 : tensor<4x1xf32>, tensor<f32>) outs(%e2 : tensor<4x1xf32>) : tensor<4x1xf32>
  return %qs, %kr : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// A scale that every member applies stays shared on the merged result; a
// member's own divide after it folds, since scalar scales commute.
// CHECK-LABEL: func.func @fold_after_shared_scale
// CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}2.500000e-01, 3.000000e+00], [5.000000e-01, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[W]]
// CHECK:         %[[S:.*]] = hip.mul(%arg0) ins(%[[M]], %{{.*}} : tensor<4x2xf32>, tensor<f32>)
// CHECK:         %[[Q:.*]] = tensor.extract_slice %[[S]][0, 0] [4, 1]
// CHECK:         %[[K:.*]] = tensor.extract_slice %[[S]][0, 1] [4, 1]
// CHECK-NOT:     hip.div
// CHECK-NOT:     hip.mul
// CHECK:         return %[[Q]], %[[K]]
func.func @fold_after_shared_scale(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %h0 = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %h1 = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %c = hip.constant {value = dense<4.0> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %qh = hip.mul(%ctx) ins(%q, %h0 : tensor<4x1xf32>, tensor<f32>) outs(%e0 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %qd = hip.div(%ctx) ins(%qh, %c : tensor<4x1xf32>, tensor<f32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %kh = hip.mul(%ctx) ins(%k, %h1 : tensor<4x1xf32>, tensor<f32>) outs(%e2 : tensor<4x1xf32>) -> tensor<4x1xf32>
  return %qd, %kh : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// Must not fold: the member's own op is an add of a tensor, a multiply by a
// constant that is not a scalar, a multiply by a scalar that is not a
// constant, a constant divided by the result, or a divide by zero. The
// merged weights are the plain concatenation and each op stays on its slice.
// CHECK-LABEL: func.func @keep_not_foldable
// CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00], [1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00]]> : tensor<2x6xf32>}
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[W]]
// CHECK-DAG:     hip.add(%arg0)
// CHECK-DAG:     hip.mul(%arg0) ins(%{{.*}}, %{{.*}} : tensor<4x1xf32>, tensor<1xf32>)
// CHECK-DAG:     hip.mul(%arg0) ins(%{{.*}}, %arg3 : tensor<4x1xf32>, tensor<f32>)
// CHECK-DAG:     hip.div(%arg0) ins(%{{.*}}, %{{.*}} : tensor<f32>, tensor<4x1xf32>)
// CHECK-DAG:     hip.div(%arg0) ins(%{{.*}}, %{{.*}} : tensor<4x1xf32>, tensor<f32>)
func.func @keep_not_foldable(%ctx: !hip.context, %x: tensor<4x2xf32>,
                             %b: tensor<4x1xf32>, %s: tensor<f32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>,
        tensor<4x1xf32>, tensor<4x1xf32>) {
  %w0 = hip.constant {value = dense<1.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w1 = hip.constant {value = dense<2.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w2 = hip.constant {value = dense<3.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w3 = hip.constant {value = dense<4.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w4 = hip.constant {value = dense<5.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %w5 = hip.constant {value = dense<6.0> : tensor<2x1xf32>} : tensor<2x1xf32>
  %c1 = hip.constant {value = dense<2.0> : tensor<1xf32>} : tensor<1xf32>
  %c = hip.constant {value = dense<2.0> : tensor<f32>} : tensor<f32>
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x1xf32>
  %e3 = tensor.empty() : tensor<4x1xf32>
  %e4 = tensor.empty() : tensor<4x1xf32>
  %e5 = tensor.empty() : tensor<4x1xf32>
  %f0 = tensor.empty() : tensor<4x1xf32>
  %f1 = tensor.empty() : tensor<4x1xf32>
  %f2 = tensor.empty() : tensor<4x1xf32>
  %f3 = tensor.empty() : tensor<4x1xf32>
  %f4 = tensor.empty() : tensor<4x1xf32>
  %p0 = hip.matmul(%ctx) ins(%x, %w0 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e0 : tensor<4x1xf32>) : tensor<4x1xf32>
  %p1 = hip.matmul(%ctx) ins(%x, %w1 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %p2 = hip.matmul(%ctx) ins(%x, %w2 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e2 : tensor<4x1xf32>) : tensor<4x1xf32>
  %p3 = hip.matmul(%ctx) ins(%x, %w3 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e3 : tensor<4x1xf32>) : tensor<4x1xf32>
  %p4 = hip.matmul(%ctx) ins(%x, %w4 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e4 : tensor<4x1xf32>) : tensor<4x1xf32>
  %p5 = hip.matmul(%ctx) ins(%x, %w5 : tensor<4x2xf32>, tensor<2x1xf32>) outs(%e5 : tensor<4x1xf32>) : tensor<4x1xf32>
  %r0 = hip.add(%ctx) ins(%p0, %b : tensor<4x1xf32>, tensor<4x1xf32>) outs(%f0 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %r1 = hip.mul(%ctx) ins(%p1, %c1 : tensor<4x1xf32>, tensor<1xf32>) outs(%f1 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %r2 = hip.mul(%ctx) ins(%p2, %s : tensor<4x1xf32>, tensor<f32>) outs(%f2 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %r3 = hip.div(%ctx) ins(%c, %p3 : tensor<f32>, tensor<4x1xf32>) outs(%f3 : tensor<4x1xf32>) : tensor<4x1xf32>
  %r4 = hip.div(%ctx) ins(%p4, %zero : tensor<4x1xf32>, tensor<f32>) outs(%f4 : tensor<4x1xf32>) : tensor<4x1xf32>
  return %r0, %r1, %r2, %r3, %r4, %p5 : tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// Must not fold: the scaled f16 weight would overflow to infinity, which the
// unmerged product followed by the scale need not reach.
// CHECK-LABEL: func.func @keep_overflow
// CHECK:         hip.constant {value = dense<{{\[\[}}6.000000e+04, 1.000000e+00]]> : tensor<1x2xf16>}
// CHECK:         hip.mul
func.func @keep_overflow(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[60000.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %c = hip.constant {value = dense<2.0> : tensor<f16>} : tensor<f16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// f16 weights are scaled in a wider type and rounded once: 3 * 0.1 (the f16
// 0.0999755859375) is 0.2999267578125, which lies halfway between two f16
// values and rounds to the even one, 0.2998046875.
// CHECK-LABEL: func.func @fold_f16_round_once
// CHECK:         hip.constant {value = dense<{{\[\[}}2.998050e-01, 1.000000e+00]]> : tensor<1x2xf16>}
// CHECK-NOT:     hip.mul
func.func @fold_f16_round_once(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[3.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %c = hip.constant {value = dense<0.1> : tensor<f16>} : tensor<f16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// Must not fold: matmul_nbits weights are packed integers with separate
// scales. The members merge as before and the multiply stays on the slice.
// CHECK-LABEL: func.func @keep_nbits
// CHECK:         %[[B:.*]] = hip.constant {value = dense<{{\[\[\[}}1, 2]], {{\[\[}}3, 4]]]> : tensor<2x1x2xui8>}
// CHECK:         %[[S:.*]] = hip.constant {value = dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf16>}
// CHECK:         %[[M:.*]] = hip.matmul_nbits
// CHECK:         %[[P:.*]] = tensor.extract_slice %[[M]][0, 0] [4, 1]
// CHECK:         hip.mul(%arg0) ins(%[[P]], %{{.*}} : tensor<4x1xf16>, tensor<f16>)
func.func @keep_nbits(%ctx: !hip.context, %x: tensor<4x4xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %b0 = hip.constant {value = dense<[[[1, 2]]]> : tensor<1x1x2xui8>} : tensor<1x1x2xui8>
  %b1 = hip.constant {value = dense<[[[3, 4]]]> : tensor<1x1x2xui8>} : tensor<1x1x2xui8>
  %s0 = hip.constant {value = dense<[1.0]> : tensor<1xf16>} : tensor<1xf16>
  %s1 = hip.constant {value = dense<[2.0]> : tensor<1xf16>} : tensor<1xf16>
  %c = hip.constant {value = dense<2.0> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<4x1xf16>
  %e1 = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %p = hip.matmul_nbits(%ctx) ins(%x, %b0, %s0 : tensor<4x4xf16>, tensor<1x1x2xui8>, tensor<1xf16>) outs(%e0 : tensor<4x1xf16>) {K = 4 : i64, N = 1 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 4 : i64, scale_elem_size = 2 : i64, zp_elem_size = 1 : i64} : tensor<4x1xf16>
  %q = hip.matmul_nbits(%ctx) ins(%x, %b1, %s1 : tensor<4x4xf16>, tensor<1x1x2xui8>, tensor<1xf16>) outs(%e1 : tensor<4x1xf16>) {K = 4 : i64, N = 1 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 4 : i64, scale_elem_size = 2 : i64, zp_elem_size = 1 : i64} : tensor<4x1xf16>
  %ps = hip.mul(%ctx) ins(%p, %c : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %ps, %q : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// The form of an import: a 3-D MatMul is a 2-D gemm and a reshape, and the
// scale reads the reshape. A scale commutes with an op that only moves
// elements, so it folds; the reshape stays.
// CHECK-LABEL: func.func @fold_behind_view
// CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}5.000000e-01, 3.000000e+00], [1.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         %[[B:.*]] = hip.constant {value = dense<[5.000000e+00, 2.000000e+01]> : tensor<2xf32>}
// CHECK:         %[[G:.*]] = hip.gemm(%arg0) ins(%arg1, %[[W]], %[[B]]
// CHECK:         %[[Q:.*]] = tensor.extract_slice %[[G]][0, 0] [4, 1]
// CHECK:         %[[K:.*]] = tensor.extract_slice %[[G]][0, 1] [4, 1]
// CHECK:         %[[QE:.*]] = tensor.expand_shape %[[Q]]
// CHECK:         %[[KE:.*]] = tensor.expand_shape %[[K]]
// CHECK-NOT:     hip.mul
// CHECK:         return %[[QE]], %[[KE]]
func.func @fold_behind_view(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<1x4x1xf32>, tensor<1x4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %bq = hip.constant {value = dense<[10.0]> : tensor<1xf32>} : tensor<1xf32>
  %bk = hip.constant {value = dense<[20.0]> : tensor<1xf32>} : tensor<1xf32>
  %c = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %q = hip.gemm(%ctx) ins(%x, %wq, %bq : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %qe = tensor.expand_shape %q [[0, 1], [2]] output_shape [1, 4, 1] : tensor<4x1xf32> into tensor<1x4x1xf32>
  %es = tensor.empty() : tensor<1x4x1xf32>
  %qs = hip.mul(%ctx) ins(%qe, %c : tensor<1x4x1xf32>, tensor<f32>) outs(%es : tensor<1x4x1xf32>) -> tensor<1x4x1xf32>
  %k = hip.gemm(%ctx) ins(%x, %wk, %bk : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %ke = tensor.expand_shape %k [[0, 1], [2]] output_shape [1, 4, 1] : tensor<4x1xf32> into tensor<1x4x1xf32>
  return %qs, %ke : tensor<1x4x1xf32>, tensor<1x4x1xf32>
}

// -----

// An imported division by a constant is a multiply by the hip.reciprocal of
// the constant. It folds as a division of the weights and bias by 4, and the
// reciprocal, with no reader left, is removed.
// CHECK-LABEL: func.func @fold_reciprocal
// CHECK:         hip.constant {value = dense<{{\[\[}}1.000000e+00, 7.500000e-01], [2.000000e+00, 1.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         hip.constant {value = dense<[1.000000e+01, 5.000000e+00]> : tensor<2xf32>}
// CHECK:         hip.gemm
// CHECK-NOT:     hip.reciprocal
// CHECK-NOT:     hip.mul
// CHECK:         return
func.func @fold_reciprocal(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<1x4x1xf32>, tensor<1x4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %bq = hip.constant {value = dense<[10.0]> : tensor<1xf32>} : tensor<1xf32>
  %bk = hip.constant {value = dense<[20.0]> : tensor<1xf32>} : tensor<1xf32>
  %d = hip.constant {value = dense<4.0> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %q = hip.gemm(%ctx) ins(%x, %wq, %bq : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %qe = tensor.expand_shape %q [[0, 1], [2]] output_shape [1, 4, 1] : tensor<4x1xf32> into tensor<1x4x1xf32>
  %k = hip.gemm(%ctx) ins(%x, %wk, %bk : tensor<4x2xf32>, tensor<2x1xf32>, tensor<1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %ke = tensor.expand_shape %k [[0, 1], [2]] output_shape [1, 4, 1] : tensor<4x1xf32> into tensor<1x4x1xf32>
  %er = tensor.empty() : tensor<f32>
  %r = hip.reciprocal(%ctx) ins(%d : tensor<f32>) outs(%er : tensor<f32>) : tensor<f32>
  %es = tensor.empty() : tensor<1x4x1xf32>
  %ks = hip.mul(%ctx) ins(%ke, %r : tensor<1x4x1xf32>, tensor<f32>) outs(%es : tensor<1x4x1xf32>) -> tensor<1x4x1xf32>
  return %qe, %ks : tensor<1x4x1xf32>, tensor<1x4x1xf32>
}

// -----

// A divide by the reciprocal of a constant is a multiply by the constant.
// CHECK-LABEL: func.func @fold_div_by_reciprocal
// CHECK:         hip.constant {value = dense<{{\[\[}}2.500000e-01, 3.000000e+00], [5.000000e-01, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK-NOT:     hip.reciprocal
// CHECK-NOT:     hip.div
func.func @fold_div_by_reciprocal(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %d = hip.constant {value = dense<0.25> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %er = tensor.empty() : tensor<f32>
  %es = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %r = hip.reciprocal(%ctx) ins(%d : tensor<f32>) outs(%er : tensor<f32>) : tensor<f32>
  %qs = hip.div(%ctx) ins(%q, %r : tensor<4x1xf32>, tensor<f32>) outs(%es : tensor<4x1xf32>) : tensor<4x1xf32>
  return %qs, %k : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// A transpose in the chain (a sequence-first layout) only moves elements: the
// negate behind it folds and the transpose stays.
// CHECK-LABEL: func.func @fold_through_transpose
// CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}-1.000000e+00, 3.000000e+00], [-2.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[W]]
// CHECK:         %[[Q:.*]] = tensor.extract_slice %[[M]][0, 0] [4, 1]
// CHECK:         %[[T:.*]] = hip.transpose(%arg0) ins(%[[Q]] :
// CHECK-NOT:     hip.neg
// CHECK:         return %[[T]]
func.func @fold_through_transpose(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<1x4xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %et = tensor.empty() : tensor<1x4xf32>
  %en = tensor.empty() : tensor<1x4xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %t = hip.transpose(%ctx) ins(%q : tensor<4x1xf32>) outs(%et : tensor<1x4xf32>) {perm = [1, 0]} : tensor<1x4xf32>
  %n = hip.neg(%ctx) ins(%t : tensor<1x4xf32>) outs(%en : tensor<1x4xf32>) : tensor<1x4xf32>
  return %n, %k : tensor<1x4xf32>, tensor<4x1xf32>
}

// -----

// Must not fold: the reshape has a second reader, which must see the
// unscaled values. The weights are unchanged and the multiply stays.
// CHECK-LABEL: func.func @keep_view_two_readers
// CHECK:         hip.constant {value = dense<{{\[\[}}1.000000e+00, 3.000000e+00], [2.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         hip.mul
func.func @keep_view_two_readers(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<1x4x1xf32>, tensor<1x4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<2.0> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %es = tensor.empty() : tensor<1x4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %qe = tensor.expand_shape %q [[0, 1], [2]] output_shape [1, 4, 1] : tensor<4x1xf32> into tensor<1x4x1xf32>
  %qs = hip.mul(%ctx) ins(%qe, %c : tensor<1x4x1xf32>, tensor<f32>) outs(%es : tensor<1x4x1xf32>) -> tensor<1x4x1xf32>
  return %qs, %qe, %k : tensor<1x4x1xf32>, tensor<1x4x1xf32>, tensor<4x1xf32>
}

// -----

// Must not fold: the reciprocal is of a value known only at run time.
// CHECK-LABEL: func.func @keep_reciprocal_of_argument
// CHECK:         hip.constant {value = dense<{{\[\[}}1.000000e+00, 3.000000e+00], [2.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         hip.reciprocal
// CHECK:         hip.mul
func.func @keep_reciprocal_of_argument(%ctx: !hip.context, %x: tensor<4x2xf32>,
                                       %d: tensor<f32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %er = tensor.empty() : tensor<f32>
  %es = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %r = hip.reciprocal(%ctx) ins(%d : tensor<f32>) outs(%er : tensor<f32>) : tensor<f32>
  %qs = hip.mul(%ctx) ins(%q, %r : tensor<4x1xf32>, tensor<f32>) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  return %qs, %k : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// The guard of the fold, in f16. A scale folds only when it cannot overflow
// or underflow where the graph does not, and the reverse.
//
// Must not fold: the graph multiplies by the reciprocal as it rounds in f16,
// and the reciprocal of 2^-16 is an infinity there. The graph gives an
// infinity for an activation of 1; the weight 2^-5 divided by 2^-16 would
// give 2048.
// CHECK-LABEL: func.func @keep_reciprocal_overflow
// CHECK:         hip.constant {value = dense<{{\[\[}}3.125000e-02, 1.000000e+00]]> : tensor<1x2xf16>}
// CHECK:         hip.reciprocal
// CHECK:         hip.mul
func.func @keep_reciprocal_overflow(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[0.03125]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %c = hip.constant {value = dense<0x0100> : tensor<f16>} : tensor<f16>
  %er = tensor.empty() : tensor<f16>
  %r = hip.reciprocal(%ctx) ins(%c : tensor<f16>) outs(%er : tensor<f16>) : tensor<f16>
  %qs = hip.mul(%ctx) ins(%q, %r : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// Must not fold: the reciprocal of 40000 is a subnormal f16 that lost bits
// (off by 0.1 percent), and the graph multiplies by that value.
// CHECK-LABEL: func.func @keep_reciprocal_underflow
// CHECK:         hip.constant {value = dense<{{\[\[}}2.000000e+00, 1.000000e+00]]> : tensor<1x2xf16>}
// CHECK:         hip.reciprocal
// CHECK:         hip.mul
func.func @keep_reciprocal_underflow(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[2.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %c = hip.constant {value = dense<40000.0> : tensor<f16>} : tensor<f16>
  %er = tensor.empty() : tensor<f16>
  %r = hip.reciprocal(%ctx) ins(%c : tensor<f16>) outs(%er : tensor<f16>) : tensor<f16>
  %qs = hip.mul(%ctx) ins(%q, %r : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// Must not fold: the weight 2^-14 scaled by 2^-11 is 2^-25, which rounds to
// zero in f16, and the output column has no normal weight. With 16
// activations of 32768 the graph gives 0.015625, and a weight of zero would
// give 0.
// CHECK-LABEL: func.func @keep_underflow_to_zero
// CHECK:         hip.constant {value = dense<{{\[\[}}6.10{{[0-9]*}}e-05, 1.000000e+00]]> : tensor<1x2xf16>}
// CHECK:         hip.mul
func.func @keep_underflow_to_zero(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[0x0400]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %c = hip.constant {value = dense<0x1000> : tensor<f16>} : tensor<f16>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// Must not fold: the weight 1.5 * 2^-14 scaled by 2^-10 is 1.5 * 2^-24,
// which rounds to the subnormal 2^-23, a third too high, and the output
// column has no normal weight.
// CHECK-LABEL: func.func @keep_underflow_loses_bits
// CHECK:         hip.constant {value = dense<{{\[\[}}9.15{{[0-9]*}}e-05, 1.000000e+00]]> : tensor<1x2xf16>}
// CHECK:         hip.mul
func.func @keep_underflow_loses_bits(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[0x0600]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %c = hip.constant {value = dense<0x1400> : tensor<f16>} : tensor<f16>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// A scaled weight in the subnormal range that keeps every bit folds: 2^-14
// times 0.5 is 2^-15 exactly.
// CHECK-LABEL: func.func @fold_subnormal_exact
// CHECK:         hip.constant {value = dense<{{\[\[}}3.05{{[0-9]*}}e-05, 1.000000e+00]]> : tensor<1x2xf16>}
// CHECK-NOT:     hip.mul
func.func @fold_subnormal_exact(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[0x0400]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %c = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// Must not fold: "times 4, times 1/8" is rounded after each step in the
// graph, so a result of 40000 overflows in the middle; weights scaled by 1/2
// would give 20000.
// CHECK-LABEL: func.func @keep_chain_overflows_between
// CHECK:         hip.constant {value = dense<{{\[\[}}3.000000e+00, 1.000000e+00]]> : tensor<1x2xf16>}
// CHECK:         hip.mul
// CHECK:         hip.mul
func.func @keep_chain_overflows_between(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[3.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %c0 = hip.constant {value = dense<4.0> : tensor<f16>} : tensor<f16>
  %c1 = hip.constant {value = dense<0.125> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<4x1xf16>
  %q0 = hip.mul(%ctx) ins(%q, %c0 : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  %qs = hip.mul(%ctx) ins(%q0, %c1 : tensor<4x1xf16>, tensor<f16>) outs(%e2 : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// Must not fold: "times 1/8, times 4" can underflow in the middle.
// CHECK-LABEL: func.func @keep_chain_underflows_between
// CHECK:         hip.constant {value = dense<{{\[\[}}3.000000e+00, 1.000000e+00]]> : tensor<1x2xf16>}
// CHECK:         hip.mul
// CHECK:         hip.mul
func.func @keep_chain_underflows_between(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[3.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %c0 = hip.constant {value = dense<0.125> : tensor<f16>} : tensor<f16>
  %c1 = hip.constant {value = dense<4.0> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<4x1xf16>
  %q0 = hip.mul(%ctx) ins(%q, %c0 : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  %qs = hip.mul(%ctx) ins(%q0, %c1 : tensor<4x1xf16>, tensor<f16>) outs(%e2 : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// A chain whose every step moves the value the same way folds: "times 1/2,
// times 1/4" is a weight scaled by 1/8.
// CHECK-LABEL: func.func @fold_chain_in_range
// CHECK:         hip.constant {value = dense<{{\[\[}}3.750000e-01, 1.000000e+00]]> : tensor<1x2xf16>}
// CHECK-NOT:     hip.mul
func.func @fold_chain_in_range(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[3.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %c0 = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %c1 = hip.constant {value = dense<0.25> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<4x1xf16>
  %q0 = hip.mul(%ctx) ins(%q, %c0 : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  %qs = hip.mul(%ctx) ins(%q0, %c1 : tensor<4x1xf16>, tensor<f16>) outs(%e2 : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// Real f16 weights hold a few elements below the normal range. Scaled by
// 0.35, the subnormal 2^-15 is rounded in the subnormal range and 2^-24
// becomes zero. Each is off by at most half the smallest subnormal number,
// which is no more than the rounding of the normal weight (1.0) of the same
// output column, so the scale folds.
// CHECK-LABEL: func.func @fold_underflow_next_to_normal
// CHECK:         hip.constant {value = dense<{{\[\[}}3.50{{[0-9]*}}e-01, 1.000000e+00], [1.06{{[0-9]*}}e-05, 1.000000e+00], [0.000000e+00, 1.000000e+00]]> : tensor<3x2xf16>}
// CHECK-NOT:     hip.mul
func.func @fold_underflow_next_to_normal(%ctx: !hip.context, %x: tensor<4x3xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[1.0], [0x0200], [0x0001]]> : tensor<3x1xf16>} : tensor<3x1xf16>
  %wk = hip.constant {value = dense<[[1.0], [1.0], [1.0]]> : tensor<3x1xf16>} : tensor<3x1xf16>
  %c = hip.constant {value = dense<0.35> : tensor<f16>} : tensor<f16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x3xf16>, tensor<3x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x3xf16>, tensor<3x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// The contract of the fold for the range of the activations, which the pass
// cannot know: a scale below 1 folds. With an activation of 40000 the f16
// product with the weight 2 overflows before the graph scales it by 0.5; the
// folded weight 1 gives 40000, the value of the model in exact arithmetic.
// The fold may thus give a finite result where the unscaled product of the
// graph overflows; it does not give an infinity or a zero where the graph
// has a finite, non-zero result (the guard above).
// CHECK-LABEL: func.func @fold_scale_below_one
// CHECK:         hip.constant {value = dense<1.000000e+00> : tensor<1x2xf16>}
// CHECK-NOT:     hip.mul
func.func @fold_scale_below_one(%ctx: !hip.context, %x: tensor<4x1xf16>)
    -> (tensor<4x1xf16>, tensor<4x1xf16>) {
  %wq = hip.constant {value = dense<[[2.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %wk = hip.constant {value = dense<[[1.0]]> : tensor<1x1xf16>} : tensor<1x1xf16>
  %c = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %eq = tensor.empty() : tensor<4x1xf16>
  %ek = tensor.empty() : tensor<4x1xf16>
  %es = tensor.empty() : tensor<4x1xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x1xf16>, tensor<1x1xf16>) outs(%eq : tensor<4x1xf16>) : tensor<4x1xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x1xf16>, tensor<1x1xf16>) outs(%ek : tensor<4x1xf16>) : tensor<4x1xf16>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf16>, tensor<f16>) outs(%es : tensor<4x1xf16>) -> tensor<4x1xf16>
  return %qs, %k : tensor<4x1xf16>, tensor<4x1xf16>
}

// -----

// Must not fold: the shared scale doubles the value and the member's own
// divide by 4 follows. In the graph a value overflows at the doubling that
// the folded order (a quarter of the weights, then the doubling) keeps.
// CHECK-LABEL: func.func @keep_after_shared_scale_out_of_range
// CHECK:         %[[W:.*]] = hip.constant {value = dense<{{\[\[}}1.000000e+00, 3.000000e+00], [2.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         %[[M:.*]] = hip.matmul(%arg0) ins(%arg1, %[[W]]
// CHECK:         %[[S:.*]] = hip.mul(%arg0) ins(%[[M]], %{{.*}} : tensor<4x2xf32>, tensor<f32>)
// CHECK:         %[[Q:.*]] = tensor.extract_slice %[[S]][0, 0] [4, 1]
// CHECK:         hip.div(%arg0) ins(%[[Q]], %{{.*}} : tensor<4x1xf32>, tensor<f32>)
func.func @keep_after_shared_scale_out_of_range(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %h0 = hip.constant {value = dense<2.0> : tensor<f32>} : tensor<f32>
  %h1 = hip.constant {value = dense<2.0> : tensor<f32>} : tensor<f32>
  %c = hip.constant {value = dense<4.0> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %qh = hip.mul(%ctx) ins(%q, %h0 : tensor<4x1xf32>, tensor<f32>) outs(%e0 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %qd = hip.div(%ctx) ins(%qh, %c : tensor<4x1xf32>, tensor<f32>) outs(%e1 : tensor<4x1xf32>) : tensor<4x1xf32>
  %kh = hip.mul(%ctx) ins(%k, %h1 : tensor<4x1xf32>, tensor<f32>) outs(%e2 : tensor<4x1xf32>) -> tensor<4x1xf32>
  return %qd, %kh : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// Must not fold: a scale above 1 would enlarge the weights in front of the
// sum. With activations [2^64, 2^64, 1], f32 weights [1, -1, 1] and a scale
// of 2^64 the graph sums to 1 and scales to 2^64; weights of 2^64 would sum
// two infinities of opposite sign. A scale moves to the weights only when it
// cannot overflow where the graph does not, which is a magnitude of at most
// 1 (the scales of an attention: 1/sqrt(d), d^-1/4).
// CHECK-LABEL: func.func @keep_enlarging_scale
// CHECK:         hip.constant {value = dense<{{\[\[}}1.000000e+00, 3.000000e+00], [2.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>}
// CHECK:         hip.mul
func.func @keep_enlarging_scale(%ctx: !hip.context, %x: tensor<4x2xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf32>} : tensor<2x1xf32>
  %c = hip.constant {value = dense<2.0> : tensor<f32>} : tensor<f32>
  %eq = tensor.empty() : tensor<4x1xf32>
  %ek = tensor.empty() : tensor<4x1xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf32>, tensor<2x1xf32>) outs(%eq : tensor<4x1xf32>) : tensor<4x1xf32>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf32>, tensor<2x1xf32>) outs(%ek : tensor<4x1xf32>) : tensor<4x1xf32>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf32>, tensor<f32>) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  return %qs, %k : tensor<4x1xf32>, tensor<4x1xf32>
}

// -----

// Must not fold: f64 members keep their scale. The scaled weights are
// computed in double, which rounds an f64 product before its underflow can
// be seen (3 * 2^-1022 scaled by 2^-53 would become 2^-1073, a third too
// high), and no kernel takes an f64 member. The members still merge.
// CHECK-LABEL: func.func @keep_f64_scale
// CHECK:         hip.constant {value = dense<{{\[\[}}1.000000e+00, 3.000000e+00], [2.000000e+00, 4.000000e+00]]> : tensor<2x2xf64>}
// CHECK:         hip.mul
func.func @keep_f64_scale(%ctx: !hip.context, %x: tensor<4x2xf64>)
    -> (tensor<4x1xf64>, tensor<4x1xf64>) {
  %wq = hip.constant {value = dense<[[1.0], [2.0]]> : tensor<2x1xf64>} : tensor<2x1xf64>
  %wk = hip.constant {value = dense<[[3.0], [4.0]]> : tensor<2x1xf64>} : tensor<2x1xf64>
  %c = hip.constant {value = dense<0.5> : tensor<f64>} : tensor<f64>
  %eq = tensor.empty() : tensor<4x1xf64>
  %ek = tensor.empty() : tensor<4x1xf64>
  %es = tensor.empty() : tensor<4x1xf64>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<4x2xf64>, tensor<2x1xf64>) outs(%eq : tensor<4x1xf64>) : tensor<4x1xf64>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<4x2xf64>, tensor<2x1xf64>) outs(%ek : tensor<4x1xf64>) : tensor<4x1xf64>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<4x1xf64>, tensor<f64>) outs(%es : tensor<4x1xf64>) -> tensor<4x1xf64>
  return %qs, %k : tensor<4x1xf64>, tensor<4x1xf64>
}
