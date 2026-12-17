// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%a: !torch.vtensor<[2,6,4],f32>) -> !torch.vtensor<[2,2,3,4],f32> {
    %dim = torch.constant.int -2
    %outer = torch.constant.int 2
    %r = torch.prims.split_dim %a, %dim, %outer : !torch.vtensor<[2,6,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[2,2,3,4],f32>
    return %r : !torch.vtensor<[2,2,3,4],f32>
  }
}
