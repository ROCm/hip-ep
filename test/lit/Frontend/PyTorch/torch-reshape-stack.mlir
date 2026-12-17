// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%x: !torch.vtensor<[2,2],f32>, %y: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4,2],f32> {
    %one = torch.constant.int 1
    %four = torch.constant.int 4
    %shape = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
    %flat = torch.aten.reshape %x, %shape : !torch.vtensor<[2,2],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
    %list = torch.prim.ListConstruct %flat, %y : (!torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>) -> !torch.list<vtensor>
    %out = torch.aten.stack %list, %one : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[4,2],f32>
    return %out : !torch.vtensor<[4,2],f32>
  }
}
