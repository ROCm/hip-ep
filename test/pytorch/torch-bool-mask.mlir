// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%arg0: !torch.vtensor<[1,17821],i1>) -> !torch.vtensor<[1,17821],i1> {
    %0 = torch.aten.bitwise_not %arg0 : !torch.vtensor<[1,17821],i1> -> !torch.vtensor<[1,17821],i1>
    return %0 : !torch.vtensor<[1,17821],i1>
  }
}
