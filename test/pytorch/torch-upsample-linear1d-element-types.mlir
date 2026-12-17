// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @f16(%x: !torch.vtensor<[1,1,4],f16>) -> !torch.vtensor<[1,1,8],f16> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %n = torch.constant.int 8
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %out = torch.operator "aten.upsample_linear1d.vec"(%x, %size, %align, %none) : (!torch.vtensor<[1,1,4],f16>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,1,8],f16>
    return %out : !torch.vtensor<[1,1,8],f16>
  }
  func.func @bf16(%x: !torch.vtensor<[1,1,4],bf16>) -> !torch.vtensor<[1,1,8],bf16> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %n = torch.constant.int 8
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %out = torch.operator "aten.upsample_linear1d.vec"(%x, %size, %align, %none) : (!torch.vtensor<[1,1,4],bf16>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,1,8],bf16>
    return %out : !torch.vtensor<[1,1,8],bf16>
  }
  func.func @f32(%x: !torch.vtensor<[1,1,4],f32>) -> !torch.vtensor<[1,1,8],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %n = torch.constant.int 8
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %out = torch.operator "aten.upsample_linear1d.vec"(%x, %size, %align, %none) : (!torch.vtensor<[1,1,4],f32>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,1,8],f32>
    return %out : !torch.vtensor<[1,1,8],f32>
  }
  func.func @f64(%x: !torch.vtensor<[1,1,4],f64>) -> !torch.vtensor<[1,1,8],f64> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %n = torch.constant.int 8
    %size = torch.prim.ListConstruct %n : (!torch.int) -> !torch.list<int>
    %out = torch.operator "aten.upsample_linear1d.vec"(%x, %size, %align, %none) : (!torch.vtensor<[1,1,4],f64>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,1,8],f64>
    return %out : !torch.vtensor<[1,1,8],f64>
  }
}
