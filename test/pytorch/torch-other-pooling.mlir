// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @avg2d(%x: !torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,1,2,2],f32> {
    %zero = torch.constant.int 0
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %none = torch.constant.none
    %kernel = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %pad = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    %y = torch.aten.avg_pool2d %x, %kernel, %kernel, %pad, %false, %false, %none : !torch.vtensor<[1,1,4,4],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,2,2],f32>
    return %y : !torch.vtensor<[1,1,2,2],f32>
  }
  func.func @avg1d(%x: !torch.vtensor<[1,1,4],f16>) -> !torch.vtensor<[1,1,2],f16> {
    %zero = torch.constant.int 0
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %kernel = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %pad = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
    %y = torch.aten.avg_pool1d %x, %kernel, %kernel, %pad, %false, %false : !torch.vtensor<[1,1,4],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[1,1,2],f16>
    return %y : !torch.vtensor<[1,1,2],f16>
  }
  func.func @max1d(%x: !torch.vtensor<[1,1,4],f16>) -> !torch.vtensor<[1,1,2],f16> {
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %kernel = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %pad = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
    %dilation = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %y = torch.aten.max_pool1d %x, %kernel, %kernel, %pad, %dilation, %false : !torch.vtensor<[1,1,4],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,2],f16>
    return %y : !torch.vtensor<[1,1,2],f16>
  }
}
