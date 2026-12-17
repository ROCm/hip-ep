// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%x: !torch.vtensor<[2],f32>) -> !torch.vtensor<[2],f32> {
    %a = torch.constant.float 1.5
    %b = torch.constant.float 2.0
    %c = torch.constant.float 0.25
    %floats = torch.prim.ListConstruct %a, %b, %c : (!torch.float, !torch.float, !torch.float) -> !torch.list<float>
    %i = torch.constant.int 3
    %j = torch.constant.int 4
    %ints = torch.prim.ListConstruct %i, %j : (!torch.int, !torch.int) -> !torch.list<int>
    return %x : !torch.vtensor<[2],f32>
  }
}
