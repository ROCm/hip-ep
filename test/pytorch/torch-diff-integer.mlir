// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @positions(%x: !torch.vtensor<[1,6],si64>, %pre: !torch.vtensor<[1,1],si64>) -> !torch.vtensor<[1,6],si64> {
    %none = torch.constant.none
    %n = torch.constant.int 1
    %dim = torch.constant.int -1
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %pre, %none) : (!torch.vtensor<[1,6],si64>, !torch.int, !torch.int, !torch.vtensor<[1,1],si64>, !torch.none) -> !torch.vtensor<[1,6],si64>
    return %out : !torch.vtensor<[1,6],si64>
  }
}
