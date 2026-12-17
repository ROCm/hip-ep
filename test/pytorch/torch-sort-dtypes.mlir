// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @sort_f64(%x: !torch.vtensor<[2,300],f64>) -> (!torch.vtensor<[2,300],f64>, !torch.vtensor<[2,300],si64>) {
    %dim = torch.constant.int -1
    %descending = torch.constant.bool false
    %values, %indices = torch.aten.sort %x, %dim, %descending : !torch.vtensor<[2,300],f64>, !torch.int, !torch.bool -> !torch.vtensor<[2,300],f64>, !torch.vtensor<[2,300],si64>
    return %values, %indices : !torch.vtensor<[2,300],f64>, !torch.vtensor<[2,300],si64>
  }
  func.func @sort_bf16(%x: !torch.vtensor<[2,300],bf16>) -> (!torch.vtensor<[2,300],bf16>, !torch.vtensor<[2,300],si64>) {
    %dim = torch.constant.int -1
    %descending = torch.constant.bool false
    %values, %indices = torch.aten.sort %x, %dim, %descending : !torch.vtensor<[2,300],bf16>, !torch.int, !torch.bool -> !torch.vtensor<[2,300],bf16>, !torch.vtensor<[2,300],si64>
    return %values, %indices : !torch.vtensor<[2,300],bf16>, !torch.vtensor<[2,300],si64>
  }
  func.func @argsort_si32(%x: !torch.vtensor<[2,300],si32>) -> !torch.vtensor<[2,300],si64> {
    %dim = torch.constant.int -1
    %descending = torch.constant.bool false
    %r = torch.aten.argsort %x, %dim, %descending : !torch.vtensor<[2,300],si32>, !torch.int, !torch.bool -> !torch.vtensor<[2,300],si64>
    return %r : !torch.vtensor<[2,300],si64>
  }
}
