// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// unbind is one view per index of the axis, so it launches no kernel.

// CHECK-LABEL: func.func @unbind
// CHECK-COUNT-3: tensor.extract_slice
// CHECK-NOT: hip.
// CHECK-NOT: torch.
func.func @unbind(%x: !torch.vtensor<[2,3,4],f32>) -> (!torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>) {
  %dim = torch.constant.int 1
  %list = torch.aten.unbind.int %x, %dim : !torch.vtensor<[2,3,4],f32>, !torch.int -> !torch.list<vtensor<[2,4],f32>>
  %a, %b, %c = torch.prim.ListUnpack %list : !torch.list<vtensor<[2,4],f32>> -> !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>
  return %a, %b, %c : !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>
}

// -----

// Grouped-query attention repeats each key/value head: one expand between two
// views.

// CHECK-LABEL: func.func @repeat_interleave_heads
// CHECK: tensor.expand_shape
// CHECK: hip.expand
// CHECK: tensor.collapse_shape
// CHECK-NOT: torch.aten
func.func @repeat_interleave_heads(%x: !torch.vtensor<[1,2,5,8],f32>) -> !torch.vtensor<[1,6,5,8],f32> {
  %repeats = torch.constant.int 3
  %dim = torch.constant.int 1
  %none = torch.constant.none
  %r = torch.aten.repeat_interleave.self_int %x, %repeats, %dim, %none : !torch.vtensor<[1,2,5,8],f32>, !torch.int, !torch.int, !torch.none -> !torch.vtensor<[1,6,5,8],f32>
  return %r : !torch.vtensor<[1,6,5,8],f32>
}

// -----

// CHECK-LABEL: func.func @unsafe_view
// CHECK: tensor.collapse_shape
// CHECK-NOT: torch.
func.func @unsafe_view(%x: !torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[6,4],f32> {
  %c6 = torch.constant.int 6
  %c4 = torch.constant.int 4
  %size = torch.prim.ListConstruct %c6, %c4 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten._unsafe_view %x, %size : !torch.vtensor<[2,3,4],f32>, !torch.list<int> -> !torch.vtensor<[6,4],f32>
  return %r : !torch.vtensor<[6,4],f32>
}

// -----

// squeeze with several dims drops those of extent one and keeps the others.

// CHECK-LABEL: func.func @squeeze_dims
// CHECK: tensor.collapse_shape {{.*}} into tensor<2x1x3xf32>
// CHECK: tensor.collapse_shape {{.*}} into tensor<2x3xf32>
// CHECK-NOT: torch.
func.func @squeeze_dims(%x: !torch.vtensor<[2,1,3,1],f32>) -> !torch.vtensor<[2,3],f32> {
  %c1 = torch.constant.int 1
  %c3 = torch.constant.int 3
  %dims = torch.prim.ListConstruct %c1, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.operator "torch.aten.squeeze.dims"(%x, %dims) : (!torch.vtensor<[2,1,3,1],f32>, !torch.list<int>) -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @hstack
// CHECK: hip.concat
// CHECK-NOT: torch.
func.func @hstack(%a: !torch.vtensor<[2,3],f32>, %b: !torch.vtensor<[2,2],f32>) -> !torch.vtensor<[2,5],f32> {
  %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,2],f32>) -> !torch.list<vtensor>
  %r = torch.aten.hstack %list : !torch.list<vtensor> -> !torch.vtensor<[2,5],f32>
  return %r : !torch.vtensor<[2,5],f32>
}

// -----

// CHECK-LABEL: func.func @vstack
// CHECK: hip.concat
// CHECK-NOT: torch.
func.func @vstack(%a: !torch.vtensor<[1,3],f32>, %b: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[3,3],f32> {
  %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[1,3],f32>, !torch.vtensor<[2,3],f32>) -> !torch.list<vtensor>
  %r = torch.operator "torch.aten.vstack"(%list) : (!torch.list<vtensor>) -> !torch.vtensor<[3,3],f32>
  return %r : !torch.vtensor<[3,3],f32>
}
