// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @argsort_short(%x: !torch.vtensor<[2,16],f32>) -> !torch.vtensor<[2,16],si64> {
    %dim = torch.constant.int -1
    %desc = torch.constant.bool false
    %r = torch.aten.argsort %x, %dim, %desc : !torch.vtensor<[2,16],f32>, !torch.int, !torch.bool -> !torch.vtensor<[2,16],si64>
    return %r : !torch.vtensor<[2,16],si64>
  }
}
