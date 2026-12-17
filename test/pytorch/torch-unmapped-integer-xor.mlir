// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%a: !torch.vtensor<[2,3],si64>, %b: !torch.vtensor<[2,3],si64>) -> !torch.vtensor<[2,3],si64> {
    %out = torch.aten.bitwise_xor.Tensor %a, %b : !torch.vtensor<[2,3],si64>, !torch.vtensor<[2,3],si64> -> !torch.vtensor<[2,3],si64>
    return %out : !torch.vtensor<[2,3],si64>
  }
}
