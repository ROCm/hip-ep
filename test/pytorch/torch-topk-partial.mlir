// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[2,300],f32>) -> (!torch.vtensor<[2,5],f32>, !torch.vtensor<[2,5],si64>) {
    %k = torch.constant.int 5
    %dim = torch.constant.int 1
    %largest = torch.constant.bool false
    %sorted = torch.constant.bool false
    %values, %indices = torch.aten.topk %x, %k, %dim, %largest, %sorted : !torch.vtensor<[2,300],f32>, !torch.int, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[2,5],f32>, !torch.vtensor<[2,5],si64>
    return %values, %indices : !torch.vtensor<[2,5],f32>, !torch.vtensor<[2,5],si64>
  }
}
