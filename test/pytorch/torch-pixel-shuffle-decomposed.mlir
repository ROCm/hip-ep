// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// The form torch-mlir's decomposition of aten.pixel_shuffle produces.
module {
  func.func @main(%a: !torch.vtensor<[1,8,3,5],f32>) -> !torch.vtensor<[1,2,6,10],f32> {
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %three = torch.constant.int 3
    %four = torch.constant.int 4
    %five = torch.constant.int 5
    %s1 = torch.prims.split_dim %a, %one, %two : !torch.vtensor<[1,8,3,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,2,4,3,5],f32>
    %s2 = torch.prims.split_dim %s1, %two, %two : !torch.vtensor<[1,2,4,3,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,2,2,2,3,5],f32>
    %p0 = torch.constant.int 0
    %p4 = torch.constant.int 4
    %p2 = torch.constant.int 2
    %p5 = torch.constant.int 5
    %p3 = torch.constant.int 3
    %perm = torch.prim.ListConstruct %p0, %one, %p4, %p2, %p5, %p3 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %t = torch.aten.permute %s2, %perm : !torch.vtensor<[1,2,2,2,3,5],f32>, !torch.list<int> -> !torch.vtensor<[1,2,3,2,5,2],f32>
    %c1 = torch.prims.collapse %t, %four, %five : !torch.vtensor<[1,2,3,2,5,2],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,2,3,2,10],f32>
    %c2 = torch.prims.collapse %c1, %two, %three : !torch.vtensor<[1,2,3,2,10],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,2,6,10],f32>
    return %c2 : !torch.vtensor<[1,2,6,10],f32>
  }
}
