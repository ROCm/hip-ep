// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%scores: !torch.vtensor<[1,17821],f32>) -> (!torch.vtensor<[1,17821],f32>, !torch.vtensor<[1,17821],si64>) {
    %lastAxis = torch.constant.int -1
    %descending = torch.constant.bool true
    %values, %indices = torch.aten.sort %scores, %lastAxis, %descending : !torch.vtensor<[1,17821],f32>, !torch.int, !torch.bool -> !torch.vtensor<[1,17821],f32>, !torch.vtensor<[1,17821],si64>
    return %values, %indices : !torch.vtensor<[1,17821],f32>, !torch.vtensor<[1,17821],si64>
  }
}
