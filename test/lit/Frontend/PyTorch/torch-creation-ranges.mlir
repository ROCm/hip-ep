// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// CHECK-LABEL: func.func @arange_end
// CHECK: hip.range
// CHECK-NOT: torch.aten
func.func @arange_end() -> !torch.vtensor<[16],si64> {
  %end = torch.constant.int 16
  %none = torch.constant.none
  %dev = torch.constant.device "cuda"
  %false = torch.constant.bool false
  %r = torch.aten.arange %end, %none, %none, %dev, %false : !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[16],si64>
  return %r : !torch.vtensor<[16],si64>
}

// -----

// CHECK-LABEL: func.func @arange_start_end_f32
// CHECK: hip.range
// CHECK-NOT: torch.aten
func.func @arange_start_end_f32() -> !torch.vtensor<[6],f32> {
  %start = torch.constant.int 2
  %end = torch.constant.int 8
  %dtype = torch.constant.int 6
  %none = torch.constant.none
  %dev = torch.constant.device "cuda"
  %false = torch.constant.bool false
  %r = torch.aten.arange.start %start, %end, %dtype, %none, %dev, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[6],f32>
  return %r : !torch.vtensor<[6],f32>
}

// -----

// CHECK-LABEL: func.func @arange_float_end
// CHECK: hip.range
// CHECK-NOT: torch.aten
func.func @arange_float_end() -> !torch.vtensor<[4],f32> {
  %end = torch.constant.float 4.000000e+00
  %none = torch.constant.none
  %dev = torch.constant.device "cuda"
  %false = torch.constant.bool false
  %r = torch.aten.arange %end, %none, %none, %dev, %false : !torch.float, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[4],f32>
  return %r : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @linspace
// CHECK: hip.constant {value = dense<[0.000000e+00, 2.500000e-01, 5.000000e-01, 7.500000e-01, 1.000000e+00]> : tensor<5xf32>}
// CHECK-NOT: torch.aten
func.func @linspace() -> !torch.vtensor<[5],f32> {
  %start = torch.constant.int 0
  %end = torch.constant.int 1
  %steps = torch.constant.int 5
  %none = torch.constant.none
  %dev = torch.constant.device "cuda"
  %false = torch.constant.bool false
  %r = torch.aten.linspace %start, %end, %steps, %none, %none, %dev, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[5],f32>
  return %r : !torch.vtensor<[5],f32>
}

// -----

// A causal mask built from ones(bool).triu(1) is folded at compile time.
// CHECK-LABEL: func.func @triu_bool_mask
// CHECK: hip.constant {value = dense<{{\[}}[false, true, true], [false, false, true], [false, false, false]]> : tensor<3x3xi1>}
// CHECK-NOT: hip.trilu
// CHECK-NOT: torch.aten
func.func @triu_bool_mask() -> !torch.vtensor<[3,3],i1> {
  %c3 = torch.constant.int 3
  %size = torch.prim.ListConstruct %c3, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %dtype = torch.constant.int 11
  %none = torch.constant.none
  %dev = torch.constant.device "cuda"
  %false = torch.constant.bool false
  %ones = torch.aten.ones %size, %dtype, %none, %dev, %false : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[3,3],i1>
  %one = torch.constant.int 1
  %r = torch.aten.triu %ones, %one : !torch.vtensor<[3,3],i1>, !torch.int -> !torch.vtensor<[3,3],i1>
  return %r : !torch.vtensor<[3,3],i1>
}

// -----

// CHECK-LABEL: func.func @tril_float_constant
// CHECK: hip.constant
// CHECK-NOT: hip.trilu
func.func @tril_float_constant() -> !torch.vtensor<[2,2],f32> {
  %c2 = torch.constant.int 2
  %size = torch.prim.ListConstruct %c2, %c2 : (!torch.int, !torch.int) -> !torch.list<int>
  %dtype = torch.constant.int 6
  %none = torch.constant.none
  %dev = torch.constant.device "cuda"
  %false = torch.constant.bool false
  %ones = torch.aten.ones %size, %dtype, %none, %dev, %false : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[2,2],f32>
  %zero = torch.constant.int 0
  %r = torch.aten.tril %ones, %zero : !torch.vtensor<[2,2],f32>, !torch.int -> !torch.vtensor<[2,2],f32>
  return %r : !torch.vtensor<[2,2],f32>
}
