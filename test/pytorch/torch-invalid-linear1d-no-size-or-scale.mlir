// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[1,1,3],f32>) -> !torch.vtensor<[1,1,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %out = torch.operator "aten.upsample_linear1d.vec"(%x, %none, %align, %none) : (!torch.vtensor<[1,1,3],f32>, !torch.none, !torch.bool, !torch.none) -> !torch.vtensor<[1,1,4],f32>
    return %out : !torch.vtensor<[1,1,4],f32>
  }
}
