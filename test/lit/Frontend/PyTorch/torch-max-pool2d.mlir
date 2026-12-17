// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%input: !torch.vtensor<[1,1,4,4],f16>) -> !torch.vtensor<[1,1,2,2],f16> {
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %kernel = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %stride = torch.prim.ListConstruct : () -> !torch.list<int>
    %pad = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    %dilation = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %result = torch.aten.max_pool2d %input, %kernel, %stride, %pad, %dilation, %false : !torch.vtensor<[1,1,4,4],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,2,2],f16>
    return %result : !torch.vtensor<[1,1,2,2],f16>
  }
}
