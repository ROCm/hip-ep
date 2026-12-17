// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[2,3],bf16>, %y: !torch.vtensor<[3],bf16>) -> (!torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,3],bf16>) {
    %one = torch.constant.int 1
    %add = torch.aten.add.Tensor %x, %y, %one : !torch.vtensor<[2,3],bf16>, !torch.vtensor<[3],bf16>, !torch.int -> !torch.vtensor<[2,3],bf16>
    %mul = torch.aten.mul.Tensor %x, %y : !torch.vtensor<[2,3],bf16>, !torch.vtensor<[3],bf16> -> !torch.vtensor<[2,3],bf16>
    %div = torch.aten.div.Tensor %x, %y : !torch.vtensor<[2,3],bf16>, !torch.vtensor<[3],bf16> -> !torch.vtensor<[2,3],bf16>
    return %add, %mul, %div : !torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,3],bf16>
  }
}
