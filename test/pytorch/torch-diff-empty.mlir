// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @order_exceeds_extent(%x: !torch.vtensor<[4,3],f32>) -> !torch.vtensor<[4,0],f32> {
    %none = torch.constant.none
    %n = torch.constant.int 5
    %dim = torch.constant.int 1
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %none, %none) : (!torch.vtensor<[4,3],f32>, !torch.int, !torch.int, !torch.none, !torch.none) -> !torch.vtensor<[4,0],f32>
    return %out : !torch.vtensor<[4,0],f32>
  }
  func.func @padded_extent_equals_order(%x: !torch.vtensor<[2,2],f32>, %pre: !torch.vtensor<[2,1],f32>) -> !torch.vtensor<[2,0],f32> {
    %none = torch.constant.none
    %n = torch.constant.int 3
    %dim = torch.constant.int 1
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %pre, %none) : (!torch.vtensor<[2,2],f32>, !torch.int, !torch.int, !torch.vtensor<[2,1],f32>, !torch.none) -> !torch.vtensor<[2,0],f32>
    return %out : !torch.vtensor<[2,0],f32>
  }
}
