// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[1,2,3,3],f32>) -> !torch.vtensor<[1,2,4,4],f32> {
    %none = torch.constant.none
    %align = torch.constant.bool false
    %sh = torch.constant.float 1.5
    %sw = torch.constant.float 1.5
    %out = torch.operator "aten.upsample_bicubic2d"(%x, %none, %align, %sh, %sw) : (!torch.vtensor<[1,2,3,3],f32>, !torch.none, !torch.bool, !torch.float, !torch.float) -> !torch.vtensor<[1,2,4,4],f32>
    return %out : !torch.vtensor<[1,2,4,4],f32>
  }
}
