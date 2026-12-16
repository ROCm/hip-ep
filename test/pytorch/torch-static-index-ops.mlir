// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%data: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,2],f32> {
    %dim = torch.constant.int 1
    %index = torch.vtensor.literal(dense<[2, 0]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %result = torch.aten.index_select %data, %dim, %index : !torch.vtensor<[2,3],f32>, !torch.int, !torch.vtensor<[2],si64> -> !torch.vtensor<[2,2],f32>
    return %result : !torch.vtensor<[2,2],f32>
  }
  func.func @scatter(%data: !torch.vtensor<[2,3],f32>, %src: !torch.vtensor<[2,2],f32>) -> !torch.vtensor<[2,3],f32> {
    %dim = torch.constant.int 1
    %index = torch.vtensor.literal(dense<[[2, 0], [1, 2]]> : tensor<2x2xsi64>) : !torch.vtensor<[2,2],si64>
    %result = torch.aten.scatter.src %data, %dim, %index, %src : !torch.vtensor<[2,3],f32>, !torch.int, !torch.vtensor<[2,2],si64>, !torch.vtensor<[2,2],f32> -> !torch.vtensor<[2,3],f32>
    return %result : !torch.vtensor<[2,3],f32>
  }
  func.func @one_hot() -> !torch.vtensor<[2,3],si64> {
    %depth = torch.constant.int -1
    %index = torch.vtensor.literal(dense<[2, 0]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %result = torch.aten.one_hot %index, %depth : !torch.vtensor<[2],si64>, !torch.int -> !torch.vtensor<[2,3],si64>
    return %result : !torch.vtensor<[2,3],si64>
  }
  func.func @nearest(%data: !torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<[1,1,4,4],f32> {
    %four = torch.constant.int 4
    %size = torch.prim.ListConstruct %four, %four : (!torch.int, !torch.int) -> !torch.list<int>
    %none = torch.constant.none
    %result = torch.aten.upsample_nearest2d.vec %data, %size, %none : !torch.vtensor<[1,1,2,2],f32>, !torch.list<int>, !torch.none -> !torch.vtensor<[1,1,4,4],f32>
    return %result : !torch.vtensor<[1,1,4,4],f32>
  }
  func.func @index_put(%data: !torch.vtensor<[2,3],f32>, %values: !torch.vtensor<[2],f32>) -> !torch.vtensor<[2,3],f32> {
    %rows = torch.vtensor.literal(dense<[0, -1]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %cols = torch.vtensor.literal(dense<[2, 0]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %indices = torch.prim.ListConstruct %rows, %cols : (!torch.vtensor<[2],si64>, !torch.vtensor<[2],si64>) -> !torch.list<vtensor>
    %false = torch.constant.bool false
    %result = torch.aten.index_put.hacked_twin %data, %indices, %values, %false : !torch.vtensor<[2,3],f32>, !torch.list<vtensor>, !torch.vtensor<[2],f32>, !torch.bool -> !torch.vtensor<[2,3],f32>
    return %result : !torch.vtensor<[2,3],f32>
  }
}
