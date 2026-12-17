// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @bf16_casts(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %bf16 = torch.constant.int 15
    %half = torch.constant.int 5
    %float = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %a = torch.aten.to.dtype %x, %bf16, %false, %false, %none : !torch.vtensor<[4],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],bf16>
    %b = torch.prims.convert_element_type %a, %half : !torch.vtensor<[4],bf16>, !torch.int -> !torch.vtensor<[4],f16>
    %c = torch.aten.to.dtype %b, %bf16, %false, %false, %none : !torch.vtensor<[4],f16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],bf16>
    %out = torch.prims.convert_element_type %c, %float : !torch.vtensor<[4],bf16>, !torch.int -> !torch.vtensor<[4],f32>
    return %out : !torch.vtensor<[4],f32>
  }

  func.func @int_casts(%x: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],f32> {
    %int = torch.constant.int 3
    %long = torch.constant.int 4
    %float = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %a = torch.aten.to.dtype %x, %int, %false, %false, %none : !torch.vtensor<[4],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],si32>
    %b = torch.prims.convert_element_type %a, %long : !torch.vtensor<[4],si32>, !torch.int -> !torch.vtensor<[4],si64>
    %c = torch.prims.convert_element_type %b, %int : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[4],si32>
    %out = torch.aten.to.dtype %c, %float, %false, %false, %none : !torch.vtensor<[4],si32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],f32>
    return %out : !torch.vtensor<[4],f32>
  }
  func.func @half_to_int_and_bool(%x: !torch.vtensor<[4],f16>) -> (!torch.vtensor<[4],si32>, !torch.vtensor<[4],si64>, !torch.vtensor<[4],i1>) {
    %int = torch.constant.int 3
    %long = torch.constant.int 4
    %bool = torch.constant.int 11
    %false = torch.constant.bool false
    %none = torch.constant.none
    %a = torch.aten.to.dtype %x, %int, %false, %false, %none : !torch.vtensor<[4],f16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],si32>
    %b = torch.prims.convert_element_type %x, %long : !torch.vtensor<[4],f16>, !torch.int -> !torch.vtensor<[4],si64>
    %c = torch.aten.to.dtype %x, %bool, %false, %false, %none : !torch.vtensor<[4],f16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],i1>
    return %a, %b, %c : !torch.vtensor<[4],si32>, !torch.vtensor<[4],si64>, !torch.vtensor<[4],i1>
  }

  func.func @bfloat_to_bool(%x: !torch.vtensor<[4],bf16>) -> !torch.vtensor<[4],i1> {
    %bool = torch.constant.int 11
    %out = torch.prims.convert_element_type %x, %bool : !torch.vtensor<[4],bf16>, !torch.int -> !torch.vtensor<[4],i1>
    return %out : !torch.vtensor<[4],i1>
  }

  func.func @float_to_long(%x: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],si64> {
    %long = torch.constant.int 4
    %false = torch.constant.bool false
    %none = torch.constant.none
    %out = torch.aten.to.dtype %x, %long, %false, %false, %none : !torch.vtensor<[4],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4],si64>
    return %out : !torch.vtensor<[4],si64>
  }
}
