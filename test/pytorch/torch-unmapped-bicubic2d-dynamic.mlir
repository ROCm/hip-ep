// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[1,2,?,3],f32>) -> !torch.vtensor<[1,2,4,6],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %h = torch.constant.int 4
    %w = torch.constant.int 6
    %size = torch.prim.ListConstruct %h, %w : (!torch.int, !torch.int) -> !torch.list<int>
    %out = torch.operator "aten.upsample_bicubic2d.vec"(%x, %size, %align, %none) : (!torch.vtensor<[1,2,?,3],f32>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,2,4,6],f32>
    return %out : !torch.vtensor<[1,2,4,6],f32>
  }
}
