// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A dynamic view is a collapse or expand only when the requested sizes are the
// products that reassociation implies. The tensor types alone cannot tell
// [s0, s1, 4] -> [s1, s0 * 4] from [s0, s1, 4] -> [s0, s1 * 4]: the first is a
// reshape that regroups the elements, and a collapse would read them wrongly.

// CHECK-LABEL: func.func @view_regroups(
// CHECK-NOT: tensor.collapse_shape
// CHECK: tensor.reshape {{.*}} : (tensor<?x?x4xf32>, tensor<2xi64>) -> tensor<?x?xf32>
// CHECK-NOT: torch.
module {
  func.func @view_regroups(%arg0: !torch.vtensor<[?,?,4],f32>) -> !torch.vtensor<[?,?],f32> {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int4 = torch.constant.int 4
    %d0 = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,?,4],f32>, !torch.int -> !torch.int
    %d1 = torch.aten.size.int %arg0, %int1 : !torch.vtensor<[?,?,4],f32>, !torch.int -> !torch.int
    %m = torch.aten.mul.int %d0, %int4 : !torch.int, !torch.int -> !torch.int
    %l = torch.prim.ListConstruct %d1, %m : (!torch.int, !torch.int) -> !torch.list<int>
    %r = torch.aten.view %arg0, %l : !torch.vtensor<[?,?,4],f32>, !torch.list<int> -> !torch.vtensor<[?,?],f32>
    return %r : !torch.vtensor<[?,?],f32>
  }
}

// -----

// The sizes that match the grouping stay a collapse.

// CHECK-LABEL: func.func @view_merges_leading(
// CHECK: tensor.collapse_shape {{.*}} {{\[\[0, 1\], \[2\]\]}} : tensor<?x?x4xf32> into tensor<?x4xf32>
// CHECK-NOT: tensor.reshape
// CHECK-NOT: torch.
module {
  func.func @view_merges_leading(%arg0: !torch.vtensor<[?,?,4],f32>) -> !torch.vtensor<[?,4],f32> {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int4 = torch.constant.int 4
    %d0 = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,?,4],f32>, !torch.int -> !torch.int
    %d1 = torch.aten.size.int %arg0, %int1 : !torch.vtensor<[?,?,4],f32>, !torch.int -> !torch.int
    %m = torch.aten.mul.int %d0, %d1 : !torch.int, !torch.int -> !torch.int
    %l = torch.prim.ListConstruct %m, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
    %r = torch.aten.view %arg0, %l : !torch.vtensor<[?,?,4],f32>, !torch.list<int> -> !torch.vtensor<[?,4],f32>
    return %r : !torch.vtensor<[?,4],f32>
  }
}

// -----

// A -1 takes whatever keeps the element count, so it matches its group.

// CHECK-LABEL: func.func @view_infers(
// CHECK: tensor.collapse_shape {{.*}} {{\[\[0, 1\], \[2\]\]}} : tensor<?x?x4xf32> into tensor<?x4xf32>
// CHECK-NOT: torch.
module {
  func.func @view_infers(%arg0: !torch.vtensor<[?,?,4],f32>) -> !torch.vtensor<[?,4],f32> {
    %int4 = torch.constant.int 4
    %intm1 = torch.constant.int -1
    %l = torch.prim.ListConstruct %intm1, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
    %r = torch.aten.view %arg0, %l : !torch.vtensor<[?,?,4],f32>, !torch.list<int> -> !torch.vtensor<[?,4],f32>
    return %r : !torch.vtensor<[?,4],f32>
  }
}

// -----

// An expansion needs the same proof: the leading size comes from another
// tensor, so nothing ties [?, 32] to [x, 5, 32] and the view is a reshape.

// CHECK-LABEL: func.func @view_unrelated_expand(
// CHECK-NOT: tensor.expand_shape
// CHECK: tensor.reshape {{.*}} : (tensor<?x32xf32>, tensor<3xi64>) -> tensor<?x5x32xf32>
// CHECK-NOT: torch.
module {
  func.func @view_unrelated_expand(%arg0: !torch.vtensor<[?,32],f32>, %arg1: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?,5,32],f32> {
    %int0 = torch.constant.int 0
    %int5 = torch.constant.int 5
    %int32 = torch.constant.int 32
    %x = torch.aten.size.int %arg1, %int0 : !torch.vtensor<[?],f32>, !torch.int -> !torch.int
    %l = torch.prim.ListConstruct %x, %int5, %int32 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %r = torch.aten.view %arg0, %l : !torch.vtensor<[?,32],f32>, !torch.list<int> -> !torch.vtensor<[?,5,32],f32>
    return %r : !torch.vtensor<[?,5,32],f32>
  }
}
