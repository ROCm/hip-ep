// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[300,2],f32>) -> (!torch.vtensor<[300,2],f32>, !torch.vtensor<[300,2],si64>) {
    %dim = torch.constant.int 0
    %descending = torch.constant.bool true
    %values, %indices = torch.aten.sort %x, %dim, %descending : !torch.vtensor<[300,2],f32>, !torch.int, !torch.bool -> !torch.vtensor<[300,2],f32>, !torch.vtensor<[300,2],si64>
    return %values, %indices : !torch.vtensor<[300,2],f32>, !torch.vtensor<[300,2],si64>
  }
}
