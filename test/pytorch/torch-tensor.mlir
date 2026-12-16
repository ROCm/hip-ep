// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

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
}
