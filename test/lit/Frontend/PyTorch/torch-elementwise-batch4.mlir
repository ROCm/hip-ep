// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @log2
// CHECK: hip.log
// CHECK: hip.mul
// CHECK-NOT: torch.aten
func.func @log2(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.log2 %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @log10
// CHECK: hip.log
// CHECK: hip.mul
// CHECK-NOT: torch.aten
func.func @log10(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.log10 %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @exp2
// CHECK: hip.mul
// CHECK: hip.exp
// CHECK-NOT: torch.aten
func.func @exp2(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.exp2 %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @expm1
// CHECK: hip.exp
// CHECK: hip.sub
// CHECK-NOT: torch.aten
func.func @expm1(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.expm1 %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @tan
// CHECK: hip.sin
// CHECK: hip.cos
// CHECK: hip.div
// CHECK-NOT: torch.aten
func.func @tan(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.tan %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @sinh
// CHECK: hip.exp
// CHECK: hip.neg
// CHECK: hip.exp
// CHECK: hip.sub
// CHECK: hip.mul
// CHECK-NOT: torch.aten
func.func @sinh(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.sinh %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @cosh
// CHECK: hip.exp
// CHECK: hip.neg
// CHECK: hip.exp
// CHECK: hip.add
// CHECK: hip.mul
// CHECK-NOT: torch.aten
func.func @cosh(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.cosh %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @nan_to_num
// CHECK: hip.isnan
// CHECK: hip.where
// CHECK: hip.where
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @nan_to_num(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %none = torch.constant.none
  %r = torch.aten.nan_to_num %x, %none, %none, %none : !torch.vtensor<[2,8],f32>, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @where_scalar_other
// CHECK-NOT: hip.not
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @where_scalar_other(%m: !torch.vtensor<[2,8],i1>, %x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %s = torch.constant.float 0xFFF0000000000000
  %r = torch.aten.where.ScalarOther %m, %x, %s : !torch.vtensor<[2,8],i1>, !torch.vtensor<[2,8],f32>, !torch.float -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @where_scalar_self
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @where_scalar_self(%m: !torch.vtensor<[2,8],i1>, %x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %s = torch.constant.float 5.000000e-01
  %r = torch.aten.where.ScalarSelf %m, %s, %x : !torch.vtensor<[2,8],i1>, !torch.float, !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @maximum_keeps_nan
// CHECK: hip.isnan
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @maximum_keeps_nan(%x: !torch.vtensor<[2,8],f32>, %y: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.maximum %x, %y : !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @minimum_keeps_nan
// CHECK: hip.isnan
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @minimum_keeps_nan(%x: !torch.vtensor<[2,8],f32>, %y: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.minimum %x, %y : !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @fmax
// CHECK: hip.isnan
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @fmax(%x: !torch.vtensor<[2,8],f32>, %y: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.fmax %x, %y : !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @fmin
// CHECK: hip.isnan
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @fmin(%x: !torch.vtensor<[2,8],f32>, %y: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.fmin %x, %y : !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @clamp_tensor
// CHECK: hip.isnan
// CHECK: hip.where
// CHECK: hip.isnan
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @clamp_tensor(%x: !torch.vtensor<[2,8],f32>, %lo: !torch.vtensor<[2,8],f32>, %hi: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.clamp.Tensor %x, %lo, %hi : !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @lerp_scalar
// CHECK: hip.sub
// CHECK: hip.mul
// CHECK: hip.add
// CHECK-NOT: torch.aten
func.func @lerp_scalar(%x: !torch.vtensor<[2,8],f32>, %y: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %w = torch.constant.float 3.000000e-01
  %r = torch.aten.lerp.Scalar %x, %y, %w : !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.float -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @addcmul
// CHECK: hip.mul
// CHECK: hip.mul
// CHECK: hip.add
// CHECK-NOT: torch.aten
func.func @addcmul(%x: !torch.vtensor<[2,8],f32>, %a: !torch.vtensor<[2,8],f32>, %b: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %v = torch.constant.float 5.000000e-01
  %r = torch.aten.addcmul %x, %a, %b, %v : !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.float -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @addcdiv
// CHECK: hip.div
// CHECK: hip.mul
// CHECK: hip.add
// CHECK-NOT: torch.aten
func.func @addcdiv(%x: !torch.vtensor<[2,8],f32>, %a: !torch.vtensor<[2,8],f32>, %b: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %v = torch.constant.float 5.000000e-01
  %r = torch.aten.addcdiv %x, %a, %b, %v : !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.float -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @isinf
// CHECK: hip.or
// CHECK-NOT: torch.aten
func.func @isinf(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],i1> {
  %r = torch.aten.isinf %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],i1>
  return %r : !torch.vtensor<[2,8],i1>
}

// -----

// CHECK-LABEL: func.func @bool_or
// CHECK: hip.or
// CHECK-NOT: torch.aten
func.func @bool_or(%a: !torch.vtensor<[2,8],i1>, %b: !torch.vtensor<[2,8],i1>) -> !torch.vtensor<[2,8],i1> {
  %r = torch.aten.__or__.Tensor %a, %b : !torch.vtensor<[2,8],i1>, !torch.vtensor<[2,8],i1> -> !torch.vtensor<[2,8],i1>
  return %r : !torch.vtensor<[2,8],i1>
}
