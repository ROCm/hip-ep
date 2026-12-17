// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
module {
  func.func @main(%mask: !torch.vtensor<[2],i1>) -> !torch.vtensor<[2,12],i1> {
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %three = torch.constant.int 3
    %repeats = torch.prim.ListConstruct %two, %three : (!torch.int, !torch.int) -> !torch.list<int>
    %repeat = torch.aten.tile %mask, %repeats : !torch.vtensor<[2],i1>, !torch.list<int> -> !torch.vtensor<[2,6],i1>
    %list = torch.prim.ListConstruct %repeat, %repeat : (!torch.vtensor<[2,6],i1>, !torch.vtensor<[2,6],i1>) -> !torch.list<vtensor>
    %out = torch.aten.cat %list, %one : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[2,12],i1>
    return %out : !torch.vtensor<[2,12],i1>
  }
}
