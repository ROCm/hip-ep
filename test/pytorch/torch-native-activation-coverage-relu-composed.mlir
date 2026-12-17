// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %relu = torch.aten.relu %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %neg = torch.aten.neg %relu : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    return %neg : !torch.vtensor<[2,3],f32>
  }
}
