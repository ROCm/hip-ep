// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%y: !torch.vtensor<[1,1,4],f32>) -> !torch.vtensor<[1,1,2],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %two = torch.constant.int 2
    %size = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %linear = torch.operator "torch.aten.upsample_linear1d.vec"(%y, %size, %false, %none) : (!torch.vtensor<[1,1,4],f32>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,1,2],f32>
    return %linear : !torch.vtensor<[1,1,2],f32>
  }
}
