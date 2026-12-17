// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @dim0(%v: !torch.vtensor<[4,3,2],f32>, %g: !torch.vtensor<[4,1,1],f32>) -> !torch.vtensor<[4,3,2],f32> {
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[4,3,2],f32>, !torch.vtensor<[4,1,1],f32>, !torch.int) -> !torch.vtensor<[4,3,2],f32>
    return %out : !torch.vtensor<[4,3,2],f32>
  }
  func.func @middle(%v: !torch.vtensor<[2,3,4],f32>, %g: !torch.vtensor<[1,3,1],f32>) -> !torch.vtensor<[2,3,4],f32> {
    %dim = torch.constant.int 1
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[2,3,4],f32>, !torch.vtensor<[1,3,1],f32>, !torch.int) -> !torch.vtensor<[2,3,4],f32>
    return %out : !torch.vtensor<[2,3,4],f32>
  }
  func.func @whole(%v: !torch.vtensor<[3,4],f32>, %g: !torch.vtensor<[],f32>) -> !torch.vtensor<[3,4],f32> {
    %dim = torch.constant.int -1
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[],f32>, !torch.int) -> !torch.vtensor<[3,4],f32>
    return %out : !torch.vtensor<[3,4],f32>
  }
  func.func @vector(%v: !torch.vtensor<[5],f32>, %g: !torch.vtensor<[5],f32>) -> !torch.vtensor<[5],f32> {
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[5],f32>, !torch.vtensor<[5],f32>, !torch.int) -> !torch.vtensor<[5],f32>
    return %out : !torch.vtensor<[5],f32>
  }
}
