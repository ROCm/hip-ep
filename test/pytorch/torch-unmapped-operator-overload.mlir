// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[4,5],f32>) -> !torch.vtensor<[4,4],f32> {
    %none = torch.constant.none
    %n = torch.constant.int 1
    %dim = torch.constant.int -1
    %r = torch.operator "torch.aten.diff.unlisted"(%x, %n, %dim, %none, %none) : (!torch.vtensor<[4,5],f32>, !torch.int, !torch.int, !torch.none, !torch.none) -> !torch.vtensor<[4,4],f32>
    return %r : !torch.vtensor<[4,4],f32>
  }
}
