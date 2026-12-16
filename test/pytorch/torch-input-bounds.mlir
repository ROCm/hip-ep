// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%mask: !torch.vtensor<[2,4],i1>, %half: !torch.vtensor<[2,4],f16>, %full: !torch.vtensor<[2,4],f32>) -> (!torch.vtensor<[2],si64>, !torch.vtensor<[],f16>, !torch.vtensor<[2,4],f16>, !torch.vtensor<[2,4],f32>) {
    %false = torch.constant.bool false
    %none = torch.constant.none
    %minus_one = torch.constant.int -1
    %lower = torch.constant.int -50000
    %upper = torch.constant.int 50000
    %axes = torch.prim.ListConstruct %minus_one : (!torch.int) -> !torch.list<int>
    %count = torch.aten.sum.dim_IntList %mask, %axes, %false, %none : !torch.vtensor<[2,4],i1>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[2],si64>
    %maximum = torch.aten.max %half : !torch.vtensor<[2,4],f16> -> !torch.vtensor<[],f16>
    %clamped = torch.aten.clamp %half, %lower, %upper : !torch.vtensor<[2,4],f16>, !torch.int, !torch.int -> !torch.vtensor<[2,4],f16>
    %floor = torch.aten.floor %full : !torch.vtensor<[2,4],f32> -> !torch.vtensor<[2,4],f32>
    %log = torch.aten.log %floor : !torch.vtensor<[2,4],f32> -> !torch.vtensor<[2,4],f32>
    return %count, %maximum, %clamped, %log : !torch.vtensor<[2],si64>, !torch.vtensor<[],f16>, !torch.vtensor<[2,4],f16>, !torch.vtensor<[2,4],f32>
  }
}
