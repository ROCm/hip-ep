// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[2,3],bf16>) -> !torch.vtensor<[2,3],bf16> {
    %sigmoid = torch.aten.sigmoid %x : !torch.vtensor<[2,3],bf16> -> !torch.vtensor<[2,3],bf16>
    return %sigmoid : !torch.vtensor<[2,3],bf16>
  }
}
