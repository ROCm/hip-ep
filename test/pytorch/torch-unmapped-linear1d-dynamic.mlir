// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[1,2,?],f32>) -> !torch.vtensor<[1,2,8],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %n = torch.constant.int 8
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %out = torch.operator "aten.upsample_linear1d.vec"(%x, %size, %align, %none) : (!torch.vtensor<[1,2,?],f32>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,2,8],f32>
    return %out : !torch.vtensor<[1,2,8],f32>
  }
}
