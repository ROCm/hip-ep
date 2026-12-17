// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%q: !torch.vtensor<[1,12,11,64],f16>, %k: !torch.vtensor<[1,12,11,64],f16>, %v: !torch.vtensor<[1,12,11,64],f16>, %mask: !torch.vtensor<[1,1,11,11],f16>) -> !torch.vtensor<[1,12,11,64],f16> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %dropout = torch.constant.float 0.0
    %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %mask, %dropout, %false, %none, %false : !torch.vtensor<[1,12,11,64],f16>, !torch.vtensor<[1,12,11,64],f16>, !torch.vtensor<[1,12,11,64],f16>, !torch.vtensor<[1,1,11,11],f16>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,12,11,64],f16>
    return %out : !torch.vtensor<[1,12,11,64],f16>
  }

  func.func @boolean_mask(%q: !torch.vtensor<[1,2,3,4],f32>, %k: !torch.vtensor<[1,2,5,4],f32>, %v: !torch.vtensor<[1,2,5,6],f32>, %mask: !torch.vtensor<[3,5],i1>) -> !torch.vtensor<[1,2,3,6],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %dropout = torch.constant.float 0.0
    %out = torch.aten.scaled_dot_product_attention %q, %k, %v, %mask, %dropout, %false, %none, %false : !torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[1,2,5,4],f32>, !torch.vtensor<[1,2,5,6],f32>, !torch.vtensor<[3,5],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,2,3,6],f32>
    return %out : !torch.vtensor<[1,2,3,6],f32>
  }
}
