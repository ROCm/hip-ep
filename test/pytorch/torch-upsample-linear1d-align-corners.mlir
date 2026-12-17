// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @size(%x: !torch.vtensor<[1,1,4],f32>) -> !torch.vtensor<[1,1,7],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool true
    %n = torch.constant.int 7
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %out = torch.operator "aten.upsample_linear1d"(%x, %size, %align, %none) : (!torch.vtensor<[1,1,4],f32>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,1,7],f32>
    return %out : !torch.vtensor<[1,1,7],f32>
  }
  func.func @scale_factor(%x: !torch.vtensor<[1,1,3],f32>) -> !torch.vtensor<[1,1,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool true
    %f = torch.constant.float 1.5
    %scales = torch.prim.ListConstruct %f : (!torch.float) -> !torch.list<float>
    %out = torch.operator "aten.upsample_linear1d.vec"(%x, %none, %align, %scales) : (!torch.vtensor<[1,1,3],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,1,4],f32>
    return %out : !torch.vtensor<[1,1,4],f32>
  }
  func.func @size_and_scale(%x: !torch.vtensor<[1,1,3],f32>) -> !torch.vtensor<[1,1,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool true
    %n = torch.constant.int 4
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %f = torch.constant.float 1.5
    %out = torch.operator "aten.upsample_linear1d"(%x, %size, %align, %f) : (!torch.vtensor<[1,1,3],f32>, !torch.list<int>, !torch.bool, !torch.float) -> !torch.vtensor<[1,1,4],f32>
    return %out : !torch.vtensor<[1,1,4],f32>
  }
}
