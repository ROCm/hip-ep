// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%a: !torch.vtensor<[1,2,4],f32>) -> (!torch.vtensor<[1,2,2,3],f32>, !torch.vtensor<[2,2],f16>) {
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %three = torch.constant.int 3
    %half = torch.constant.int 5
    %dims = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %squeeze = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %shifts = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %sizes = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %flip = torch.aten.flip %a, %dims : !torch.vtensor<[1,2,4],f32>, !torch.list<int> -> !torch.vtensor<[1,2,4],f32>
    %roll = torch.aten.roll %flip, %shifts, %dims : !torch.vtensor<[1,2,4],f32>, !torch.list<int>, !torch.list<int> -> !torch.vtensor<[1,2,4],f32>
    %unfold = torch.aten.unfold %roll, %two, %three, %one : !torch.vtensor<[1,2,4],f32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1,2,2,3],f32>
    %parts = torch.aten.split_with_sizes %roll, %sizes, %two : !torch.vtensor<[1,2,4],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor>
    %head, %tail = "torch.prim.ListUnpack"(%parts) : (!torch.list<vtensor>) -> (!torch.vtensor<[1,2,2],f32>, !torch.vtensor<[1,2,2],f32>)
    %collapsed = torch.prims.collapse %head, %one, %one : !torch.vtensor<[1,2,2],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,2,2],f32>
    %zero = torch.constant.int 0
    %first = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
    %squeezed = torch.prims.squeeze %collapsed, %first : !torch.vtensor<[1,2,2],f32>, !torch.list<int> -> !torch.vtensor<[2,2],f32>
    %cast = torch.prims.convert_element_type %squeezed, %half : !torch.vtensor<[2,2],f32>, !torch.int -> !torch.vtensor<[2,2],f16>
    return %unfold, %cast : !torch.vtensor<[1,2,2,3],f32>, !torch.vtensor<[2,2],f16>
  }
}
