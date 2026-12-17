// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @argsort(%x: !torch.vtensor<[2,257],f32>) -> !torch.vtensor<[2,257],si64> {
    %dim = torch.constant.int -1
    %desc = torch.constant.bool false
    %r = torch.aten.argsort %x, %dim, %desc : !torch.vtensor<[2,257],f32>, !torch.int, !torch.bool -> !torch.vtensor<[2,257],si64>
    return %r : !torch.vtensor<[2,257],si64>
  }
  func.func @argsort_stable(%x: !torch.vtensor<[2,257],f32>) -> !torch.vtensor<[2,257],si64> {
    %stable = torch.constant.bool false
    %dim = torch.constant.int -1
    %desc = torch.constant.bool true
    %r = torch.operator "torch.aten.argsort.stable"(%x, %stable, %dim, %desc) : (!torch.vtensor<[2,257],f32>, !torch.bool, !torch.int, !torch.bool) -> !torch.vtensor<[2,257],si64>
    return %r : !torch.vtensor<[2,257],si64>
  }
}
