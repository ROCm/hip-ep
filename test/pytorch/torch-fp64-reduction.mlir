// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%input: !torch.vtensor<[1,11,768],f32>) -> !torch.vtensor<[1,11,768],f64> {
    %dtype = torch.constant.int 7
    %false = torch.constant.bool false
    %none = torch.constant.none
    %wide = torch.aten.to.dtype %input, %dtype, %false, %false, %none : !torch.vtensor<[1,11,768],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,11,768],f64>
    return %wide : !torch.vtensor<[1,11,768],f64>
  }
}
