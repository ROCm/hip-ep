// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

func.func @clamp(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %lo = torch.constant.float -2.000000e+00
  %hi = torch.constant.float 5.000000e+00
  %r = torch.aten.clamp %x, %lo, %hi : !torch.vtensor<[2,3],f32>, !torch.float, !torch.float -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL: func.func @clamp(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// Lower bound first (x < lo ? lo : x), then upper bound (hi < y ? hi : y); both leave NaN untouched.
// CHECK: %[[LO:.*]] = hip.constant {value = dense<-2.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[LM:.*]] = hip.less({{.*}}) ins(%[[X]], %[[LO]] : tensor<2x3xf32>, tensor<f32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: %[[A:.*]] = hip.where({{.*}}) ins(%[[LM]], %[[LO]], %[[X]] : tensor<2x3xi1>, tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: %[[HI:.*]] = hip.constant {value = dense<5.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[HM:.*]] = hip.less({{.*}}) ins(%[[HI]], %[[A]] : tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: %[[B:.*]] = hip.where({{.*}}) ins(%[[HM]], %[[HI]], %[[A]] : tensor<2x3xi1>, tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: return %[[B]] : tensor<2x3xf32>
// CHECK-NOT: torch.

// -----


func.func @hardtanh(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %lo = torch.constant.float -1.000000e+00
  %hi = torch.constant.float 1.000000e+00
  %r = torch.aten.hardtanh %x, %lo, %hi : !torch.vtensor<[2,3],f32>, !torch.float, !torch.float -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL: func.func @hardtanh(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[LO:.*]] = hip.constant {value = dense<-1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[LM:.*]] = hip.less({{.*}}) ins(%[[X]], %[[LO]] : tensor<2x3xf32>, tensor<f32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: %[[A:.*]] = hip.where({{.*}}) ins(%[[LM]], %[[LO]], %[[X]] : tensor<2x3xi1>, tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: %[[HI:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[HM:.*]] = hip.less({{.*}}) ins(%[[HI]], %[[A]] : tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: %[[B:.*]] = hip.where({{.*}}) ins(%[[HM]], %[[HI]], %[[A]] : tensor<2x3xi1>, tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: return %[[B]] : tensor<2x3xf32>
// CHECK-NOT: torch.

// -----


func.func @leaky_relu(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %slope = torch.constant.float 2.000000e-01
  %r = torch.aten.leaky_relu %x, %slope : !torch.vtensor<[2,3],f32>, !torch.float -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL: func.func @leaky_relu(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[R:.*]] = hip.leaky_relu({{.*}}) ins(%[[X]] : tensor<2x3xf32>) outs({{.*}}) {alpha = 2.000000e-01 : f64} : tensor<2x3xf32>
// CHECK: return %[[R]] : tensor<2x3xf32>
// CHECK-NOT: torch.

// -----


// A negative slope is valid: x = -2 with slope -0.5 gives 1.
func.func @leaky_relu_negative_slope(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %slope = torch.constant.float -5.000000e-01
  %r = torch.aten.leaky_relu %x, %slope : !torch.vtensor<[2,3],f32>, !torch.float -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL: func.func @leaky_relu_negative_slope(
// CHECK: hip.leaky_relu({{.*}}) ins(%{{.*}} : tensor<2x3xf32>) outs({{.*}}) {alpha = -5.000000e-01 : f64} : tensor<2x3xf32>
// CHECK-NOT: torch.

// -----


func.func @gelu_none(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %mode = torch.constant.str "none"
  %r = torch.aten.gelu %x, %mode : !torch.vtensor<[2,3],f32>, !torch.str -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL: func.func @gelu_none(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// The default (exact) mode carries no approximate attribute.
// CHECK: %[[R:.*]] = hip.gelu({{.*}}) ins(%[[X]] : tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK-NOT: approximate
// CHECK: return %[[R]] : tensor<2x3xf32>
// CHECK-NOT: torch.

// -----


func.func @gelu_tanh(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %mode = torch.constant.str "tanh"
  %r = torch.aten.gelu %x, %mode : !torch.vtensor<[2,3],f32>, !torch.str -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL: func.func @gelu_tanh(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[R:.*]] = hip.gelu({{.*}}) ins(%[[X]] : tensor<2x3xf32>) outs({{.*}}) {approximate = "tanh"} : tensor<2x3xf32>
// CHECK: return %[[R]] : tensor<2x3xf32>
// CHECK-NOT: torch.

// -----


func.func @rsqrt(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %r = torch.aten.rsqrt %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL: func.func @rsqrt(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[S:.*]] = hip.sqrt({{.*}}) ins(%[[X]] : tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: %[[R:.*]] = hip.reciprocal({{.*}}) ins(%[[S]] : tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: return %[[R]] : tensor<2x3xf32>
// CHECK-NOT: torch.

// -----


func.func @sign(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %r = torch.aten.sign %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL: func.func @sign(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// NaN inputs are mapped to 0 (where(isnan(x), 0, sign(x))).
// CHECK: %[[S:.*]] = hip.sign({{.*}}) ins(%[[X]] : tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: %[[N:.*]] = hip.isnan({{.*}}) ins(%[[X]] : tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: %[[Z:.*]] = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[R:.*]] = hip.where({{.*}}) ins(%[[N]], %[[Z]], %[[S]] : tensor<2x3xi1>, tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: return %[[R]] : tensor<2x3xf32>
// CHECK-NOT: torch.

// -----


func.func @isfinite(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],i1> {
  %r = torch.aten.isfinite %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],i1>
  return %r : !torch.vtensor<[2,3],i1>
}

// CHECK-LABEL: func.func @isfinite(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xi1>
// isfinite(x) is |x| < inf; the comparison is false for NaN.
// CHECK: %[[A:.*]] = hip.abs({{.*}}) ins(%[[X]] : tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: %[[INF:.*]] = hip.constant {value = dense<0x7F800000> : tensor<f32>} : tensor<f32>
// CHECK: %[[R:.*]] = hip.less({{.*}}) ins(%[[A]], %[[INF]] : tensor<2x3xf32>, tensor<f32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: return %[[R]] : tensor<2x3xi1>
// CHECK-NOT: torch.

// -----


func.func @maximum_i64(%a: !torch.vtensor<[4],si64>, %b: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],si64> {
  %r = torch.aten.maximum %a, %b : !torch.vtensor<[4],si64>, !torch.vtensor<[4],si64> -> !torch.vtensor<[4],si64>
  return %r : !torch.vtensor<[4],si64>
}

// CHECK-LABEL: func.func @maximum_i64(
// CHECK-SAME: %{{.*}}: !hip.context, %[[A:.*]]: tensor<4xi64>, %[[B:.*]]: tensor<4xi64>) -> tensor<4xi64>
// max(a, b) = a < b ? b : a
// CHECK: %[[M:.*]] = hip.less({{.*}}) ins(%[[A]], %[[B]] : tensor<4xi64>, tensor<4xi64>) outs({{.*}}) : tensor<4xi1>
// CHECK: %[[R:.*]] = hip.where({{.*}}) ins(%[[M]], %[[B]], %[[A]] : tensor<4xi1>, tensor<4xi64>, tensor<4xi64>) outs({{.*}}) : tensor<4xi64>
// CHECK: return %[[R]] : tensor<4xi64>
// CHECK-NOT: torch.

// -----


func.func @minimum_i64(%a: !torch.vtensor<[4],si64>, %b: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],si64> {
  %r = torch.aten.minimum %a, %b : !torch.vtensor<[4],si64>, !torch.vtensor<[4],si64> -> !torch.vtensor<[4],si64>
  return %r : !torch.vtensor<[4],si64>
}

// CHECK-LABEL: func.func @minimum_i64(
// CHECK-SAME: %{{.*}}: !hip.context, %[[A:.*]]: tensor<4xi64>, %[[B:.*]]: tensor<4xi64>) -> tensor<4xi64>
// min(a, b) = a < b ? a : b
// CHECK: %[[M:.*]] = hip.less({{.*}}) ins(%[[A]], %[[B]] : tensor<4xi64>, tensor<4xi64>) outs({{.*}}) : tensor<4xi1>
// CHECK: %[[R:.*]] = hip.where({{.*}}) ins(%[[M]], %[[A]], %[[B]] : tensor<4xi1>, tensor<4xi64>, tensor<4xi64>) outs({{.*}}) : tensor<4xi64>
// CHECK: return %[[R]] : tensor<4xi64>
// CHECK-NOT: torch.

// -----


func.func @logical_xor(%a: !torch.vtensor<[4],i1>, %b: !torch.vtensor<[4],i1>) -> !torch.vtensor<[4],i1> {
  %r = torch.aten.logical_xor %a, %b : !torch.vtensor<[4],i1>, !torch.vtensor<[4],i1> -> !torch.vtensor<[4],i1>
  return %r : !torch.vtensor<[4],i1>
}

// CHECK-LABEL: func.func @logical_xor(
// CHECK-SAME: %{{.*}}: !hip.context, %[[A:.*]]: tensor<4xi1>, %[[B:.*]]: tensor<4xi1>) -> tensor<4xi1>
// a xor b is not(a == b).
// CHECK: %[[E:.*]] = hip.equal({{.*}}) ins(%[[A]], %[[B]] : tensor<4xi1>, tensor<4xi1>) outs({{.*}}) : tensor<4xi1>
// CHECK: %[[R:.*]] = hip.not({{.*}}) ins(%[[E]] : tensor<4xi1>) outs({{.*}}) : tensor<4xi1>
// CHECK: return %[[R]] : tensor<4xi1>
// CHECK-NOT: torch.

// -----


func.func @eq_scalar(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],i1> {
  %s = torch.constant.float 3.000000e+00
  %r = torch.aten.eq.Scalar %x, %s : !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[4],i1>
  return %r : !torch.vtensor<[4],i1>
}

// CHECK-LABEL: func.func @eq_scalar(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<4xf32>) -> tensor<4xi1>
// CHECK: %[[S:.*]] = hip.constant {value = dense<3.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[R:.*]] = hip.equal({{.*}}) ins(%[[X]], %[[S]] : tensor<4xf32>, tensor<f32>) outs({{.*}}) : tensor<4xi1>
// CHECK: return %[[R]] : tensor<4xi1>
// CHECK-NOT: torch.

// -----


func.func @ne_scalar(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],i1> {
  %s = torch.constant.float 3.000000e+00
  %r = torch.aten.ne.Scalar %x, %s : !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[4],i1>
  return %r : !torch.vtensor<[4],i1>
}

// CHECK-LABEL: func.func @ne_scalar(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<4xf32>) -> tensor<4xi1>
// ne is not(equal), so NaN != s is true.
// CHECK: %[[S:.*]] = hip.constant {value = dense<3.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[E:.*]] = hip.equal({{.*}}) ins(%[[X]], %[[S]] : tensor<4xf32>, tensor<f32>) outs({{.*}}) : tensor<4xi1>
// CHECK: %[[R:.*]] = hip.not({{.*}}) ins(%[[E]] : tensor<4xi1>) outs({{.*}}) : tensor<4xi1>
// CHECK: return %[[R]] : tensor<4xi1>
// CHECK-NOT: torch.

// -----


func.func @lt_scalar(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],i1> {
  %s = torch.constant.float 3.000000e+00
  %r = torch.aten.lt.Scalar %x, %s : !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[4],i1>
  return %r : !torch.vtensor<[4],i1>
}

// CHECK-LABEL: func.func @lt_scalar(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<4xf32>) -> tensor<4xi1>
// CHECK: %[[S:.*]] = hip.constant {value = dense<3.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[R:.*]] = hip.less({{.*}}) ins(%[[X]], %[[S]] : tensor<4xf32>, tensor<f32>) outs({{.*}}) : tensor<4xi1>
// CHECK: return %[[R]] : tensor<4xi1>
// CHECK-NOT: torch.

// -----


func.func @le_scalar(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],i1> {
  %s = torch.constant.float 3.000000e+00
  %r = torch.aten.le.Scalar %x, %s : !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[4],i1>
  return %r : !torch.vtensor<[4],i1>
}

// CHECK-LABEL: func.func @le_scalar(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<4xf32>) -> tensor<4xi1>
// x <= s is (x < s) or (x == s).
// CHECK: %[[S:.*]] = hip.constant {value = dense<3.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[L:.*]] = hip.less({{.*}}) ins(%[[X]], %[[S]] : tensor<4xf32>, tensor<f32>) outs({{.*}}) : tensor<4xi1>
// CHECK: %[[E:.*]] = hip.equal({{.*}}) ins(%[[X]], %[[S]] : tensor<4xf32>, tensor<f32>) outs({{.*}}) : tensor<4xi1>
// CHECK: %[[R:.*]] = hip.or({{.*}}) ins(%[[L]], %[[E]] : tensor<4xi1>, tensor<4xi1>) outs({{.*}}) : tensor<4xi1>
// CHECK: return %[[R]] : tensor<4xi1>
// CHECK-NOT: torch.

// -----


func.func @gt_scalar(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],i1> {
  %s = torch.constant.float 3.000000e+00
  %r = torch.aten.gt.Scalar %x, %s : !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[4],i1>
  return %r : !torch.vtensor<[4],i1>
}

// CHECK-LABEL: func.func @gt_scalar(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<4xf32>) -> tensor<4xi1>
// x > s is s < x (operands swapped).
// CHECK: %[[S:.*]] = hip.constant {value = dense<3.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[R:.*]] = hip.less({{.*}}) ins(%[[S]], %[[X]] : tensor<f32>, tensor<4xf32>) outs({{.*}}) : tensor<4xi1>
// CHECK: return %[[R]] : tensor<4xi1>
// CHECK-NOT: torch.

// -----


func.func @ge_scalar(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],i1> {
  %s = torch.constant.float 3.000000e+00
  %r = torch.aten.ge.Scalar %x, %s : !torch.vtensor<[4],f32>, !torch.float -> !torch.vtensor<[4],i1>
  return %r : !torch.vtensor<[4],i1>
}

// CHECK-LABEL: func.func @ge_scalar(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<4xf32>) -> tensor<4xi1>
// x >= s is (s < x) or (s == x).
// CHECK: %[[S:.*]] = hip.constant {value = dense<3.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[L:.*]] = hip.less({{.*}}) ins(%[[S]], %[[X]] : tensor<f32>, tensor<4xf32>) outs({{.*}}) : tensor<4xi1>
// CHECK: %[[E:.*]] = hip.equal({{.*}}) ins(%[[S]], %[[X]] : tensor<f32>, tensor<4xf32>) outs({{.*}}) : tensor<4xi1>
// CHECK: %[[R:.*]] = hip.or({{.*}}) ins(%[[L]], %[[E]] : tensor<4xi1>, tensor<4xi1>) outs({{.*}}) : tensor<4xi1>
// CHECK: return %[[R]] : tensor<4xi1>
// CHECK-NOT: torch.
