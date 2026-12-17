// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%boxes: !torch.vtensor<[1,4,3],f32>, %index: !torch.vtensor<[1,2,3],si64>) -> !torch.vtensor<[1,2,3],f32> {
    %axis = torch.constant.int -2
    %false = torch.constant.bool false
    %selected = torch.aten.gather %boxes, %axis, %index, %false : !torch.vtensor<[1,4,3],f32>, !torch.int, !torch.vtensor<[1,2,3],si64>, !torch.bool -> !torch.vtensor<[1,2,3],f32>
    return %selected : !torch.vtensor<[1,2,3],f32>
  }
}
