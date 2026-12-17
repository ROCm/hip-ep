// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%half: !torch.vtensor<[2,3],f16>, %bfloat: !torch.vtensor<[2,3],bf16>) -> (!torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],bf16>) {
    %abs = torch.aten.abs %half : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    %neg = torch.aten.neg %half : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    %bneg = torch.aten.neg %bfloat : !torch.vtensor<[2,3],bf16> -> !torch.vtensor<[2,3],bf16>
    return %abs, %neg, %bneg : !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],bf16>
  }
}
