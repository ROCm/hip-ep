// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%x: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[1,4],f32> {
    %y = torch.aten.silu %x : !torch.vtensor<[1,4],f32> -> !torch.vtensor<[1,4],f32>
    return %y : !torch.vtensor<[1,4],f32>
  }
}
