// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%input: !torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[3],f32> {
    %zero = torch.constant.int 0
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %none = torch.constant.none
    %axes = torch.prim.ListConstruct %zero, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %sum = torch.aten.sum.dim_IntList %input, %axes, %false, %none : !torch.vtensor<[2,3,4],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[3],f32>
    return %sum : !torch.vtensor<[3],f32>
  }
  func.func @sum_all(%input: !torch.vtensor<[4],si64>) -> !torch.vtensor<[],si64> {
    %false = torch.constant.bool false
    %none = torch.constant.none
    %axes = torch.prim.ListConstruct : () -> !torch.list<int>
    %sum = torch.aten.sum.dim_IntList %input, %axes, %false, %none : !torch.vtensor<[4],si64>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[],si64>
    return %sum : !torch.vtensor<[],si64>
  }
}
