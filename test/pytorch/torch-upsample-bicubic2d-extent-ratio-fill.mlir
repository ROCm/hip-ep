// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @ratio_fill(%x: !torch.vtensor<[1,2,3,3],f32>) -> !torch.vtensor<[1,2,4,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %h = torch.constant.int 4
    %w = torch.constant.int 4
    %size = torch.prim.ListConstruct %h, %w : (!torch.int, !torch.int) -> !torch.list<int>
    %sw = torch.constant.float 1.5
    %out = torch.operator "aten.upsample_bicubic2d"(%x, %size, %align, %none, %sw) : (!torch.vtensor<[1,2,3,3],f32>, !torch.list<int>, !torch.bool, !torch.none, !torch.float) -> !torch.vtensor<[1,2,4,4],f32>
    return %out : !torch.vtensor<[1,2,4,4],f32>
  }
}
