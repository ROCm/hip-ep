// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @hardswish
// CHECK: hip.add
// CHECK: hip.where
// CHECK: hip.mul
// CHECK: hip.div
// CHECK-NOT: torch.aten
func.func @hardswish(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.hardswish %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @hardsigmoid
// CHECK: hip.add
// CHECK: hip.where
// CHECK: hip.div
// CHECK-NOT: torch.aten
func.func @hardsigmoid(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.hardsigmoid %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @elu
// CHECK: hip.exp
// CHECK: hip.sub
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @elu(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %alpha = torch.constant.float 1.000000e+00
  %scale = torch.constant.float 1.000000e+00
  %iscale = torch.constant.float 1.000000e+00
  %r = torch.aten.elu %x, %alpha, %scale, %iscale : !torch.vtensor<[2,8],f32>, !torch.float, !torch.float, !torch.float -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @selu
// CHECK: hip.exp
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @selu(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.selu %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @mish
// CHECK: hip.tanh
// CHECK: hip.mul
// CHECK-NOT: torch.aten
func.func @mish(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.mish %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @log_sigmoid
// CHECK: hip.neg
// CHECK: hip.neg
// CHECK-NOT: torch.aten
func.func @log_sigmoid(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %r = torch.aten.log_sigmoid %x : !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// CHECK-LABEL: func.func @threshold
// CHECK: hip.where
// CHECK-NOT: torch.aten
func.func @threshold(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %t = torch.constant.float 1.000000e-01
  %v = torch.constant.float 0.000000e+00
  %r = torch.aten.threshold %x, %t, %v : !torch.vtensor<[2,8],f32>, !torch.float, !torch.float -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// glu takes two slice views of the last dim and launches only sigmoid and mul.
// CHECK-LABEL: func.func @glu
// CHECK: tensor.extract_slice
// CHECK: hip.sigmoid
// CHECK: tensor.extract_slice
// CHECK: hip.mul
// CHECK-NOT: torch.aten
func.func @glu(%x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,4],f32> {
  %dim = torch.constant.int -1
  %r = torch.aten.glu %x, %dim : !torch.vtensor<[2,8],f32>, !torch.int -> !torch.vtensor<[2,4],f32>
  return %r : !torch.vtensor<[2,4],f32>
}
