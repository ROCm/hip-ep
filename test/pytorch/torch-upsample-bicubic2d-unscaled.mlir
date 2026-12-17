// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @same_extent(%x: !torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %f0 = torch.constant.float 1.2
    %f1 = torch.constant.float 1.2
    %scales = torch.prim.ListConstruct %f0, %f1 : (!torch.float, !torch.float) -> !torch.list<float>
    %out = torch.operator "aten.upsample_bicubic2d.vec"(%x, %none, %align, %scales) : (!torch.vtensor<[1,2,4,4],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,2,4,4],f32>
    return %out : !torch.vtensor<[1,2,4,4],f32>
  }
  func.func @same_extent_scales(%x: !torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %h = torch.constant.int 4
    %w = torch.constant.int 4
    %size = torch.prim.ListConstruct %h, %w : (!torch.int, !torch.int) -> !torch.list<int>
    %sh = torch.constant.float 1.2
    %sw = torch.constant.float 1.2
    %out = torch.operator "aten.upsample_bicubic2d"(%x, %size, %align, %sh, %sw) : (!torch.vtensor<[1,2,4,4],f32>, !torch.list<int>, !torch.bool, !torch.float, !torch.float) -> !torch.vtensor<[1,2,4,4],f32>
    return %out : !torch.vtensor<[1,2,4,4],f32>
  }
  func.func @exact(%x: !torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,8,8],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %f0 = torch.constant.float 2.0
    %f1 = torch.constant.float 2.0
    %scales = torch.prim.ListConstruct %f0, %f1 : (!torch.float, !torch.float) -> !torch.list<float>
    %out = torch.operator "aten.upsample_bicubic2d.vec"(%x, %none, %align, %scales) : (!torch.vtensor<[1,2,4,4],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,2,8,8],f32>
    return %out : !torch.vtensor<[1,2,8,8],f32>
  }
  func.func @align(%x: !torch.vtensor<[1,2,3,3],f32>) -> !torch.vtensor<[1,2,4,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool true
    %f0 = torch.constant.float 1.5
    %f1 = torch.constant.float 1.5
    %scales = torch.prim.ListConstruct %f0, %f1 : (!torch.float, !torch.float) -> !torch.list<float>
    %out = torch.operator "aten.upsample_bicubic2d.vec"(%x, %none, %align, %scales) : (!torch.vtensor<[1,2,3,3],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,2,4,4],f32>
    return %out : !torch.vtensor<[1,2,4,4],f32>
  }
}
