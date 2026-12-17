// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @sort_stable_false(%x: !torch.vtensor<[2,257],f32>) -> (!torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>) {
    %stable = torch.constant.bool false
    %dim = torch.constant.int -1
    %desc = torch.constant.bool false
    %values, %indices = torch.operator "torch.aten.sort.stable"(%x, %stable, %dim, %desc) : (!torch.vtensor<[2,257],f32>, !torch.bool, !torch.int, !torch.bool) -> (!torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>)
    return %values, %indices : !torch.vtensor<[2,257],f32>, !torch.vtensor<[2,257],si64>
  }
  func.func @sort_stable_none(%x: !torch.vtensor<[3,300],f16>) -> (!torch.vtensor<[3,300],f16>, !torch.vtensor<[3,300],si64>) {
    %stable = torch.constant.none
    %dim = torch.constant.int -1
    %desc = torch.constant.bool true
    %values, %indices = torch.operator "torch.aten.sort.stable"(%x, %stable, %dim, %desc) : (!torch.vtensor<[3,300],f16>, !torch.none, !torch.int, !torch.bool) -> (!torch.vtensor<[3,300],f16>, !torch.vtensor<[3,300],si64>)
    return %values, %indices : !torch.vtensor<[3,300],f16>, !torch.vtensor<[3,300],si64>
  }
}
