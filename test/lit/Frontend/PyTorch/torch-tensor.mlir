// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s


// Torch dtype codes 5/6/3 (f16/f32/i32) become ONNX element-type codes in
// hip.cast's `to` (10/1/6). Constants are materialized with their value so
// that the checks below can pin the dtype conversion of literals.

// CHECK-NOT: torch.
// CHECK-LABEL: func.func @main
// CHECK-SAME: (%{{.*}}: !hip.context, %{{.*}}: tensor<1x11x768xf32>) -> tensor<768x11xf32>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<1x11x768xf32>) outs(%{{.*}} : tensor<1x11x768xf16>) {to = 10 : i64} : tensor<1x11x768xf16>
// view(-1, 768) of 1x11x768 is a flatten followed by a split.
// CHECK: tensor.collapse_shape %{{.*}} {{\[\[0, 1, 2\]\]}} : tensor<1x11x768xf16> into tensor<8448xf16>
// CHECK: tensor.expand_shape %{{.*}} {{\[\[0, 1\]\]}} output_shape [11, 768] : tensor<8448xf16> into tensor<11x768xf16>
// permute [-1, 0] normalizes to [1, 0].
// CHECK: hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<11x768xf16>) outs(%{{.*}} : tensor<768x11xf16>) {perm = [1, 0]} : tensor<768x11xf16>
// transpose.int(0, 1) and transpose.int(0, -1) on a rank-2 tensor.
// CHECK: hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<768x11xf16>) outs(%{{.*}} : tensor<11x768xf16>) {perm = [1, 0]} : tensor<11x768xf16>
// CHECK: hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<11x768xf16>) outs(%{{.*}} : tensor<768x11xf16>) {perm = [1, 0]} : tensor<768x11xf16>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<768x11xf16>) outs(%{{.*}} : tensor<768x11xf32>) {to = 1 : i64} : tensor<768x11xf32>
// CHECK: return %{{.*}} : tensor<768x11xf32>

// CHECK-LABEL: func.func @float_to_int
// CHECK-SAME: tensor<2x3x4x5xf32>) -> tensor<2x3x4x5xi32>
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<2x3x4x5xf32>) outs(%{{.*}} : tensor<2x3x4x5xi32>) {to = 6 : i64} : tensor<2x3x4x5xi32>

// to.device on a literal folds to a constant of the requested dtype.
// CHECK-LABEL: func.func @device_literal_to_float
// CHECK-SAME: -> tensor<f32>
// FIXME(review): the intermediate FP64 literal is still materialized as a dead
// hip.constant even though FP64 casts are rejected elsewhere.
// CHECK: hip.constant {value = dense<1.000000e-05> : tensor<f64>} : tensor<f64>
// 1e-5 rounded to f32.
// CHECK: [[C:%.*]] = hip.constant {value = dense<9.99999974E-6> : tensor<f32>} : tensor<f32>
// CHECK: return [[C]] : tensor<f32>

// CHECK-LABEL: func.func @device_literal_to_int
// CHECK-SAME: -> tensor<i32>
// CHECK: hip.constant {value = dense<0> : tensor<i64>} : tensor<i64>
// CHECK: [[C:%.*]] = hip.constant {value = dense<0> : tensor<i32>} : tensor<i32>
// CHECK: return [[C]] : tensor<i32>

// CHECK-LABEL: func.func @device_int_literal_to_float
// CHECK-SAME: -> tensor<f32>
// CHECK: hip.constant {value = dense<0> : tensor<i64>} : tensor<i64>
// CHECK: [[C:%.*]] = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: return [[C]] : tensor<f32>
// CHECK-NOT: torch.

module {
  func.func @main(%arg0: !torch.vtensor<[1,11,768],f32>) -> !torch.vtensor<[768,11],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %half = torch.constant.int 5
    %float = torch.constant.int 6
    %infer = torch.constant.int -1
    %hidden = torch.constant.int 768
    %dim0 = torch.constant.int 0
    %dim1 = torch.constant.int 1
    %cast = torch.aten.to.dtype %arg0, %half, %false, %false, %none : !torch.vtensor<[1,11,768],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,11,768],f16>
    %flatten = torch.prim.ListConstruct %infer, %hidden : (!torch.int, !torch.int) -> !torch.list<int>
    %view = torch.aten.view %cast, %flatten : !torch.vtensor<[1,11,768],f16>, !torch.list<int> -> !torch.vtensor<[11,768],f16>
    %axes = torch.prim.ListConstruct %infer, %dim0 : (!torch.int, !torch.int) -> !torch.list<int>
    %permuted = torch.aten.permute %view, %axes : !torch.vtensor<[11,768],f16>, !torch.list<int> -> !torch.vtensor<[768,11],f16>
    %transposed = torch.aten.transpose.int %permuted, %dim0, %dim1 : !torch.vtensor<[768,11],f16>, !torch.int, !torch.int -> !torch.vtensor<[11,768],f16>
    %restored = torch.aten.transpose.int %transposed, %dim0, %infer : !torch.vtensor<[11,768],f16>, !torch.int, !torch.int -> !torch.vtensor<[768,11],f16>
    %out = torch.aten.to.dtype %restored, %float, %false, %false, %none : !torch.vtensor<[768,11],f16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[768,11],f32>
    return %out : !torch.vtensor<[768,11],f32>
  }

  func.func @float_to_int(%arg0: !torch.vtensor<[2,3,4,5],f32>) -> !torch.vtensor<[2,3,4,5],si32> {
    %dtype = torch.constant.int 3
    %false = torch.constant.bool false
    %none = torch.constant.none
    %out = torch.aten.to.dtype %arg0, %dtype, %false, %false, %none : !torch.vtensor<[2,3,4,5],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,3,4,5],si32>
    return %out : !torch.vtensor<[2,3,4,5],si32>
  }

  func.func @device_literal_to_float() -> !torch.vtensor<[],f32> {
    %input = torch.vtensor.literal(dense<1.000000e-05> : tensor<f64>) : !torch.vtensor<[],f64>
    %device = torch.constant.device "cuda:0"
    %dtype = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %out = torch.aten.to.device %input, %device, %dtype, %false, %false, %none : !torch.vtensor<[],f64>, !torch.Device, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
    return %out : !torch.vtensor<[],f32>
  }

  func.func @device_literal_to_int() -> !torch.vtensor<[],si32> {
    %input = torch.vtensor.literal(dense<0> : tensor<si64>) : !torch.vtensor<[],si64>
    %device = torch.constant.device "cuda:0"
    %dtype = torch.constant.int 3
    %false = torch.constant.bool false
    %none = torch.constant.none
    %out = torch.aten.to.device %input, %device, %dtype, %false, %false, %none : !torch.vtensor<[],si64>, !torch.Device, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[],si32>
    return %out : !torch.vtensor<[],si32>
  }

  func.func @device_int_literal_to_float() -> !torch.vtensor<[],f32> {
    %input = torch.vtensor.literal(dense<0> : tensor<si64>) : !torch.vtensor<[],si64>
    %device = torch.constant.device "cuda:0"
    %dtype = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %out = torch.aten.to.device %input, %device, %dtype, %false, %false, %none : !torch.vtensor<[],si64>, !torch.Device, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
    return %out : !torch.vtensor<[],f32>
  }

  func.func @device_cuda_literal_to_float() -> !torch.vtensor<[],f32> {
    %input = torch.vtensor.literal(dense<0> : tensor<si64>) : !torch.vtensor<[],si64>
    %device = torch.constant.device "cuda"
    %dtype = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %out = torch.aten.to.device %input, %device, %dtype, %false, %false, %none : !torch.vtensor<[],si64>, !torch.Device, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
    return %out : !torch.vtensor<[],f32>
  }
}

// A bare "cuda" names the current (compile) device.
// CHECK-LABEL: func.func @device_cuda_literal_to_float
// CHECK-SAME: -> tensor<f32>
// CHECK: hip.constant {value = dense<0> : tensor<i64>} : tensor<i64>
// CHECK: [[C:%.*]] = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: return [[C]] : tensor<f32>
