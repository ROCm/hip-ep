// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @same_shape(%a: !torch.vtensor<[2,3],si64>, %b: !torch.vtensor<[2,3],si64>) -> !torch.vtensor<[2,3],si64> {
    %alpha = torch.constant.int 1
    %out = torch.aten.sub.Tensor %a, %b, %alpha : !torch.vtensor<[2,3],si64>, !torch.vtensor<[2,3],si64>, !torch.int -> !torch.vtensor<[2,3],si64>
    return %out : !torch.vtensor<[2,3],si64>
  }
}
