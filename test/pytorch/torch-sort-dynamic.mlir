// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[?,?],f32>) -> (!torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],si64>) {
    %dim = torch.constant.int -1
    %descending = torch.constant.bool false
    %values, %indices = torch.aten.sort %x, %dim, %descending : !torch.vtensor<[?,?],f32>, !torch.int, !torch.bool -> !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],si64>
    return %values, %indices : !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],si64>
  }
}
