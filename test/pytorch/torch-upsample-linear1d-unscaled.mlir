// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @size(%x: !torch.vtensor<[1,1,4],f32>) -> !torch.vtensor<[1,1,6],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %n = torch.constant.int 6
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %out = torch.operator "aten.upsample_linear1d"(%x, %size, %align, %none) : (!torch.vtensor<[1,1,4],f32>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,1,6],f32>
    return %out : !torch.vtensor<[1,1,6],f32>
  }
  func.func @factor_same_length(%x: !torch.vtensor<[1,1,4],f32>) -> !torch.vtensor<[1,1,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %f = torch.constant.float 1.2
    %scales = torch.prim.ListConstruct %f : (!torch.float) -> !torch.list<float>
    %out = torch.operator "aten.upsample_linear1d.vec"(%x, %none, %align, %scales) : (!torch.vtensor<[1,1,4],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,1,4],f32>
    return %out : !torch.vtensor<[1,1,4],f32>
  }
  func.func @factor_exact(%x: !torch.vtensor<[1,1,4],f32>) -> !torch.vtensor<[1,1,8],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %f = torch.constant.float 2.0
    %scales = torch.prim.ListConstruct %f : (!torch.float) -> !torch.list<float>
    %out = torch.operator "aten.upsample_linear1d.vec"(%x, %none, %align, %scales) : (!torch.vtensor<[1,1,4],f32>, !torch.none, !torch.bool, !torch.list<float>) -> !torch.vtensor<[1,1,8],f32>
    return %out : !torch.vtensor<[1,1,8],f32>
  }
  func.func @scale_same_length(%x: !torch.vtensor<[1,1,4],f32>) -> !torch.vtensor<[1,1,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %n = torch.constant.int 4
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %f = torch.constant.float 1.2
    %out = torch.operator "aten.upsample_linear1d"(%x, %size, %align, %f) : (!torch.vtensor<[1,1,4],f32>, !torch.list<int>, !torch.bool, !torch.float) -> !torch.vtensor<[1,1,4],f32>
    return %out : !torch.vtensor<[1,1,4],f32>
  }
  func.func @scale_exact(%x: !torch.vtensor<[1,1,4],f32>) -> !torch.vtensor<[1,1,8],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %n = torch.constant.int 8
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %f = torch.constant.float 2.0
    %out = torch.operator "aten.upsample_linear1d"(%x, %size, %align, %f) : (!torch.vtensor<[1,1,4],f32>, !torch.list<int>, !torch.bool, !torch.float) -> !torch.vtensor<[1,1,8],f32>
    return %out : !torch.vtensor<[1,1,8],f32>
  }
  func.func @scale_zero(%x: !torch.vtensor<[1,1,3],f32>) -> !torch.vtensor<[1,1,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %n = torch.constant.int 4
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %f = torch.constant.float 0.0
    %out = torch.operator "aten.upsample_linear1d"(%x, %size, %align, %f) : (!torch.vtensor<[1,1,3],f32>, !torch.list<int>, !torch.bool, !torch.float) -> !torch.vtensor<[1,1,4],f32>
    return %out : !torch.vtensor<[1,1,4],f32>
  }
  func.func @scale_negative(%x: !torch.vtensor<[1,1,3],f32>) -> !torch.vtensor<[1,1,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %n = torch.constant.int 4
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %f = torch.constant.float -1.5
    %out = torch.operator "aten.upsample_linear1d"(%x, %size, %align, %f) : (!torch.vtensor<[1,1,3],f32>, !torch.list<int>, !torch.bool, !torch.float) -> !torch.vtensor<[1,1,4],f32>
    return %out : !torch.vtensor<[1,1,4],f32>
  }
}
