// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[1,1,2,2],f32>, %y: !torch.vtensor<[1,1,4],f32>) -> (!torch.vtensor<[1,1,1,2],f32>, !torch.vtensor<[1,1,2],f32>) {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %true = torch.constant.bool true
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %grid = torch.vtensor.literal(dense<[[[[-1.0, -1.0], [1.0, 1.0]]]]> : tensor<1x1x2x2xf32>) : !torch.vtensor<[1,1,2,2],f32>
    %sampled = torch.aten.grid_sampler %x, %grid, %one, %zero, %true : !torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[1,1,2,2],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[1,1,1,2],f32>
    %size = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %linear = torch.operator "aten.upsample_linear1d.vec"(%y, %size, %false, %none) : (!torch.vtensor<[1,1,4],f32>, !torch.list<int>, !torch.bool, !torch.none) -> !torch.vtensor<[1,1,2],f32>
    return %sampled, %linear : !torch.vtensor<[1,1,1,2],f32>, !torch.vtensor<[1,1,2],f32>
  }
}
