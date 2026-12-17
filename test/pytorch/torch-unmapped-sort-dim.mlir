// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[2,257],f32>, %dim: !torch.int) -> (!torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>) {
    %descending = torch.constant.bool false
    %values, %indices = torch.aten.sort %x, %dim, %descending : !torch.vtensor<[2,257],f32>, !torch.int, !torch.bool -> !torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>
    return %values, %indices : !torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>
  }
}
