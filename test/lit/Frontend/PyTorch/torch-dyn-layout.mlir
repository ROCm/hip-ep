// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Slices, selections and concatenations keep a dynamic batch dimension: the
// sliced axis is static, the other sizes are read from the source.

// CHECK-LABEL: func.func @slice_cat(
// CHECK-SAME: tensor<?x8xf32>) -> tensor<?x8xf32>
// CHECK: [[DIM:%.+]] = tensor.dim
// CHECK: tensor.extract_slice {{.*}}[0, 0] {{\[}}[[DIM]], 4] [1, 1] : tensor<?x8xf32> to tensor<?x4xf32>
// CHECK: tensor.extract_slice {{.*}}[0, 4] {{\[}}{{%.+}}, 4] [1, 1] : tensor<?x8xf32> to tensor<?x4xf32>
// CHECK: hip.concat([[CTX:%[a-z0-9_]+]]) ins({{.*}} : tensor<?x4xf32>, tensor<?x4xf32>) outs({{.*}} : tensor<?x8xf32>)
// CHECK-NOT: torch.
module {
  func.func @slice_cat(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[?,8],f32> {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int4 = torch.constant.int 4
    %int8 = torch.constant.int 8
    %0 = torch.aten.slice.Tensor %arg0, %int1, %int0, %int4, %int1 : !torch.vtensor<[?,8],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,4],f32>
    %1 = torch.aten.slice.Tensor %arg0, %int1, %int4, %int8, %int1 : !torch.vtensor<[?,8],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,4],f32>
    %2 = torch.prim.ListConstruct %1, %0 : (!torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],f32>) -> !torch.list<vtensor>
    %3 = torch.aten.cat %2, %int1 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[?,8],f32>
    return %3 : !torch.vtensor<[?,8],f32>
  }
}

// -----

// CHECK-LABEL: func.func @select(
// CHECK: tensor.extract_slice {{.*}}[0, 2] {{\[}}{{%.+}}, 1] [1, 1] : tensor<?x8xf32> to tensor<?x1xf32>
// CHECK: tensor.collapse_shape {{.*}} : tensor<?x1xf32> into tensor<?xf32>
// CHECK-NOT: torch.
module {
  func.func @select(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[?],f32> {
    %int1 = torch.constant.int 1
    %int2 = torch.constant.int 2
    %0 = torch.aten.select.int %arg0, %int1, %int2 : !torch.vtensor<[?,8],f32>, !torch.int, !torch.int -> !torch.vtensor<[?],f32>
    return %0 : !torch.vtensor<[?],f32>
  }
}

// -----

// CHECK-LABEL: func.func @split(
// CHECK: tensor.extract_slice {{.*}}[0, 0] {{\[}}{{%.+}}, 3] [1, 1] : tensor<?x8xf32> to tensor<?x3xf32>
// CHECK: tensor.extract_slice {{.*}}[0, 3] {{\[}}{{%.+}}, 5] [1, 1] : tensor<?x8xf32> to tensor<?x5xf32>
// CHECK-NOT: torch.
module {
  func.func @split(%arg0: !torch.vtensor<[?,8],f32>) -> (!torch.vtensor<[?,3],f32>, !torch.vtensor<[?,5],f32>) {
    %int1 = torch.constant.int 1
    %int3 = torch.constant.int 3
    %int5 = torch.constant.int 5
    %0 = torch.prim.ListConstruct %int3, %int5 : (!torch.int, !torch.int) -> !torch.list<int>
    %1 = torch.aten.split_with_sizes %arg0, %0, %int1 : !torch.vtensor<[?,8],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor>
    %2:2 = torch.prim.ListUnpack %1 : !torch.list<vtensor> -> !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,5],f32>
    return %2#0, %2#1 : !torch.vtensor<[?,3],f32>, !torch.vtensor<[?,5],f32>
  }
}

// -----

// A slice and a selection along the dynamic axis itself clamp their bounds
// against the run-time extent.

// CHECK-LABEL: func.func @slice_dynamic_axis(
// CHECK: [[EXTENT:%.+]] = tensor.dim
// CHECK: arith.minsi
// CHECK: arith.divui
// CHECK: tensor.extract_slice {{.*}} : tensor<?x8xf32> to tensor<?x8xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @select_dynamic_axis(
// CHECK: [[BACK:%.+]] = tensor.dim
// CHECK: arith.addi [[BACK]]
// CHECK: tensor.extract_slice {{.*}} : tensor<?x8xf32> to tensor<1x8xf32>
module {
  func.func @slice_dynamic_axis(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[?,8],f32> {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int2 = torch.constant.int 2
    %0 = torch.aten.slice.Tensor %arg0, %int0, %int1, %int2, %int1 : !torch.vtensor<[?,8],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,8],f32>
    return %0 : !torch.vtensor<[?,8],f32>
  }
  func.func @select_dynamic_axis(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[8],f32> {
    %int0 = torch.constant.int 0
    %intm1 = torch.constant.int -1
    %0 = torch.aten.select.int %arg0, %int0, %intm1 : !torch.vtensor<[?,8],f32>, !torch.int, !torch.int -> !torch.vtensor<[8],f32>
    return %0 : !torch.vtensor<[8],f32>
  }
}

// -----

// Flip and constant padding keep a dynamic batch dimension.

// CHECK-LABEL: func.func @flip_pad(
// CHECK: [[DIM:%.+]] = tensor.dim
// CHECK: hip.reverse({{.*}}) ins({{.*}} : tensor<?x8xf32>) outs({{.*}} : tensor<?x8xf32>)
// CHECK: tensor.empty([[DIM:%.+]]) : tensor<?x10xf32>
// CHECK: hip.pad
// CHECK-NOT: torch.
module {
  func.func @flip_pad(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[?,10],f32> {
    %int1 = torch.constant.int 1
    %float0 = torch.constant.float 0.000000e+00
    %0 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
    %1 = torch.aten.flip %arg0, %0 : !torch.vtensor<[?,8],f32>, !torch.list<int> -> !torch.vtensor<[?,8],f32>
    %2 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
    %3 = torch.aten.constant_pad_nd %1, %2, %float0 : !torch.vtensor<[?,8],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[?,10],f32>
    return %3 : !torch.vtensor<[?,10],f32>
  }
}

// -----

// Equal dynamic types do not make a view or an expand a no-op: [s0, s1] viewed
// as [s1, s0] keeps its reshape, and a dynamic extent that may be 1 is still
// expanded to 3. Only a view to the identical sizes is dropped.

// CHECK-LABEL: func.func @view_swap(
// CHECK: tensor.reshape
// CHECK-NOT: torch.
module {
  func.func @view_swap(%arg0: !torch.vtensor<[?,?],f32>) -> !torch.vtensor<[?,?],f32> {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %0 = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,?],f32>, !torch.int -> !torch.int
    %1 = torch.aten.size.int %arg0, %int1 : !torch.vtensor<[?,?],f32>, !torch.int -> !torch.int
    %2 = torch.prim.ListConstruct %1, %0 : (!torch.int, !torch.int) -> !torch.list<int>
    %3 = torch.aten.view %arg0, %2 : !torch.vtensor<[?,?],f32>, !torch.list<int> -> !torch.vtensor<[?,?],f32>
    return %3 : !torch.vtensor<[?,?],f32>
  }
}

// -----

// CHECK-LABEL: func.func @view_same(
// CHECK-NOT: tensor.reshape
// CHECK-NOT: torch.
module {
  func.func @view_same(%arg0: !torch.vtensor<[?,?],f32>) -> !torch.vtensor<[?,?],f32> {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %0 = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,?],f32>, !torch.int -> !torch.int
    %1 = torch.aten.size.int %arg0, %int1 : !torch.vtensor<[?,?],f32>, !torch.int -> !torch.int
    %2 = torch.prim.ListConstruct %0, %1 : (!torch.int, !torch.int) -> !torch.list<int>
    %3 = torch.aten.view %arg0, %2 : !torch.vtensor<[?,?],f32>, !torch.list<int> -> !torch.vtensor<[?,?],f32>
    return %3 : !torch.vtensor<[?,?],f32>
  }
}

// -----

// CHECK-LABEL: func.func @expand_dynamic_one(
// CHECK: hip.expand
// CHECK-NOT: torch.
module {
  func.func @expand_dynamic_one(%arg0: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],f32> {
    %int3 = torch.constant.int 3
    %int4 = torch.constant.int 4
    %0 = torch.prim.ListConstruct %int3, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
    %false = torch.constant.bool false
    %1 = torch.aten.expand %arg0, %0, %false : !torch.vtensor<[?,4],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[?,4],f32>
    return %1 : !torch.vtensor<[?,4],f32>
  }
}

// -----

// view(-1) flattens a dynamic tensor: the only size is the element count.

// CHECK-LABEL: func.func @view_flatten(
// CHECK: tensor.collapse_shape {{.*}} : tensor<?x?xf32> into tensor<?xf32>
// CHECK-NOT: torch.
module {
  func.func @view_flatten(%arg0: !torch.vtensor<[?,?],f32>) -> !torch.vtensor<[?],f32> {
    %int-1 = torch.constant.int -1
    %0 = torch.prim.ListConstruct %int-1 : (!torch.int) -> !torch.list<int>
    %1 = torch.aten.view %arg0, %0 : !torch.vtensor<[?,?],f32>, !torch.list<int> -> !torch.vtensor<[?],f32>
    return %1 : !torch.vtensor<[?],f32>
  }
}
