// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @last(%x: !torch.vtensor<[4,5],f32>) -> !torch.vtensor<[4,4],f32> {
    %none = torch.constant.none
    %n = torch.constant.int 1
    %dim = torch.constant.int -1
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %none, %none) : (!torch.vtensor<[4,5],f32>, !torch.int, !torch.int, !torch.none, !torch.none) -> !torch.vtensor<[4,4],f32>
    return %out : !torch.vtensor<[4,4],f32>
  }
  func.func @padded(%x: !torch.vtensor<[6],f32>, %pre: !torch.vtensor<[1],f32>, %post: !torch.vtensor<[2],f32>) -> !torch.vtensor<[7],f32> {
    %n = torch.constant.int 2
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %pre, %post) : (!torch.vtensor<[6],f32>, !torch.int, !torch.int, !torch.vtensor<[1],f32>, !torch.vtensor<[2],f32>) -> !torch.vtensor<[7],f32>
    return %out : !torch.vtensor<[7],f32>
  }
}
