// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[2,8,64],bf16>) -> !torch.vtensor<[2,8,64],bf16> {
    %out = torch.aten.relu %x : !torch.vtensor<[2,8,64],bf16> -> !torch.vtensor<[2,8,64],bf16>
    return %out : !torch.vtensor<[2,8,64],bf16>
  }
}
