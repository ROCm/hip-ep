// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Tensor creation, copy and static scalar lowerings.

// CHECK-NOT: torch.

// arange(0, 5, 1) becomes hip.range over rank-0 start/limit/delta tensors.
// CHECK-LABEL: func.func @arange
// CHECK-SAME: (%{{.*}}: !hip.context) -> tensor<5xi64>
// CHECK: hip.constant {value = dense<0> : tensor<i64>} : tensor<i64>
// CHECK: hip.constant {value = dense<5> : tensor<i64>} : tensor<i64>
// CHECK: hip.constant {value = dense<1> : tensor<i64>} : tensor<i64>
// CHECK: [[INIT:%.*]] = tensor.empty() : tensor<5xi64>
// CHECK: [[R:%.*]] = hip.range(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<i64>, tensor<i64>, tensor<i64>) outs([[INIT]] : tensor<5xi64>) : tensor<5xi64>
// CHECK: return [[R]] : tensor<5xi64>

// A [1,3] source broadcast into a [2,3] destination is a hip.expand to the
// destination shape.
// CHECK-LABEL: func.func @copy
// CHECK-SAME: %{{.*}}: tensor<2x3xf32>, %[[SRC:[a-z0-9]+]]: tensor<1x3xf32>) -> tensor<2x3xf32>
// CHECK: [[SHAPE:%.*]] = hip.constant {value = dense<[2, 3]> : tensor<2xi64>} : tensor<2xi64>
// CHECK: [[INIT:%.*]] = tensor.empty() : tensor<2x3xf32>
// CHECK: [[R:%.*]] = hip.expand(%{{.*}}) ins(%[[SRC]], [[SHAPE]] : tensor<1x3xf32>, tensor<2xi64>) outs([[INIT]] : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: return [[R]] : tensor<2x3xf32>

// Same-shape copy forwards the source value.
// CHECK-LABEL: func.func @copy_same
// CHECK-SAME: %{{.*}}: tensor<2x3xf32>, %[[SRC:[a-z0-9]+]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK-NOT: hip.expand
// CHECK: return %[[SRC]] : tensor<2x3xf32>

// Contiguous strides [3, 1] for shape [2, 3] are accepted; the result is an
// uninitialized tensor.empty.
// CHECK-LABEL: func.func @empty_strided
// CHECK: [[E:%.*]] = tensor.empty() : tensor<2x3xf32>
// CHECK: return [[E]] : tensor<2x3xf32>

// fill.Scalar produces a constant; the input tensor is only used for shape.
// CHECK-LABEL: func.func @fill_scalar
// CHECK: [[F:%.*]] = hip.constant {value = dense<2.500000e+00> : tensor<2x3xf32>} : tensor<2x3xf32>
// CHECK: return [[F]] : tensor<2x3xf32>

// size.int with a negative axis folds to the static extent (3).
// CHECK-LABEL: func.func @size_int
// CHECK-SAME: -> i64
// CHECK: [[S:%.*]] = arith.constant 3 : i64
// CHECK: return [[S]] : i64

// item of a scalar literal folds to the integer.
// CHECK-LABEL: func.func @item
// CHECK-SAME: -> i64
// CHECK: [[I:%.*]] = arith.constant 7 : i64
// CHECK: return [[I]] : i64

// FIXME(review): Creation.cpp ValueIdentity emits a hip.reverse copy for clone
// and contiguous, but when applied directly to a function argument neither
// produces a copy and both results alias the argument.
// CHECK-LABEL: func.func @clone_contiguous
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>)
// CHECK-NOT: hip.reverse
// CHECK: return %[[X]], %[[X]] : tensor<2x3xf32>, tensor<2x3xf32>
// CHECK-NOT: torch.

module {
  func.func @arange() -> !torch.vtensor<[5],si64> {
    %start = torch.constant.int 0
    %end = torch.constant.int 5
    %step = torch.constant.int 1
    %long = torch.constant.int 4
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:0"
    %r = torch.aten.arange.start_step %start, %end, %step, %long, %none, %device, %false : !torch.int, !torch.int, !torch.int, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[5],si64>
    return %r : !torch.vtensor<[5],si64>
  }
  func.func @copy(%dst: !torch.vtensor<[2,3],f32>, %src: !torch.vtensor<[1,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %false = torch.constant.bool false
    %r = torch.aten.copy %dst, %src, %false : !torch.vtensor<[2,3],f32>, !torch.vtensor<[1,3],f32>, !torch.bool -> !torch.vtensor<[2,3],f32>
    return %r : !torch.vtensor<[2,3],f32>
  }
  func.func @copy_same(%dst: !torch.vtensor<[2,3],f32>, %src: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %false = torch.constant.bool false
    %r = torch.aten.copy %dst, %src, %false : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.bool -> !torch.vtensor<[2,3],f32>
    return %r : !torch.vtensor<[2,3],f32>
  }
  func.func @empty_strided() -> !torch.vtensor<[2,3],f32> {
    %two = torch.constant.int 2
    %three = torch.constant.int 3
    %one = torch.constant.int 1
    %float = torch.constant.int 6
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:0"
    %size = torch.prim.ListConstruct %two, %three : (!torch.int, !torch.int) -> !torch.list<int>
    %stride = torch.prim.ListConstruct %three, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %r = torch.aten.empty_strided %size, %stride, %float, %none, %device, %false : !torch.list<int>, !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[2,3],f32>
    return %r : !torch.vtensor<[2,3],f32>
  }
  func.func @fill_scalar(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %v = torch.constant.float 2.5
    %r = torch.aten.fill.Scalar %x, %v : !torch.vtensor<[2,3],f32>, !torch.float -> !torch.vtensor<[2,3],f32>
    return %r : !torch.vtensor<[2,3],f32>
  }
  func.func @size_int(%x: !torch.vtensor<[2,3],f32>) -> !torch.int {
    %ax = torch.constant.int -1
    %r = torch.aten.size.int %x, %ax : !torch.vtensor<[2,3],f32>, !torch.int -> !torch.int
    return %r : !torch.int
  }
  func.func @item() -> !torch.int {
    %lit = torch.vtensor.literal(dense<7> : tensor<si64>) : !torch.vtensor<[],si64>
    %r = torch.aten.item %lit : !torch.vtensor<[],si64> -> !torch.int
    return %r : !torch.int
  }
  func.func @clone_contiguous(%x: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) {
    %zero = torch.constant.int 0
    %c = torch.aten.clone %x, %zero : !torch.vtensor<[2,3],f32>, !torch.int -> !torch.vtensor<[2,3],f32>
    %d = torch.aten.contiguous %x, %zero : !torch.vtensor<[2,3],f32>, !torch.int -> !torch.vtensor<[2,3],f32>
    return %c, %d : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>
  }
}
