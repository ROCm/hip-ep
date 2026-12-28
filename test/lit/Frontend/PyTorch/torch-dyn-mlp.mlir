// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A torch.export MLP block with a dynamic batch lowers with `?` dimensions:
// every destination is sized from its operands at run time, and the shape
// symbols and bindings torch.export emitted are consumed.

// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK-SAME: tensor<?x5x16xf32>) -> tensor<?x5x16xf32>
// CHECK: [[DIM:%[a-z0-9_]+]] = tensor.dim %{{.*}}, %{{.*}} : tensor<?x5x16xf32>
// CHECK: tensor.collapse_shape %{{.*}} {{\[\[0, 1\], \[2\]\]}} : tensor<?x5x16xf32> into tensor<?x16xf32>
// CHECK: hip.matmul([[CTX]]) ins({{.*}} : tensor<?x16xf32>, tensor<16x32xf32>) outs({{.*}} : tensor<?x32xf32>) : tensor<?x32xf32>
// CHECK: tensor.expand_shape %{{.*}} {{\[\[0, 1\], \[2\]\]}} output_shape [{{.*}}, 5, 32] : tensor<?x32xf32> into tensor<?x5x32xf32>
// CHECK: hip.gelu([[CTX]]) ins({{.*}} : tensor<?x5x32xf32>) outs({{.*}} : tensor<?x5x32xf32>)
// CHECK: hip.matmul([[CTX]]) ins({{.*}} : tensor<?x32xf32>, tensor<32x16xf32>) outs({{.*}} : tensor<?x16xf32>) : tensor<?x16xf32>
// CHECK: hip.add([[CTX]]) ins({{.*}} : tensor<?x5x16xf32>, tensor<?x5x16xf32>) outs({{.*}} : tensor<?x5x16xf32>)
// CHECK: hip.gather_elements
// CHECK: hip.reduce_sum
// CHECK: return {{.*}} : tensor<?x5x16xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%arg0: !torch.vtensor<[?,5,16],f32>) -> !torch.vtensor<[?,5,16],f32> {
    %none = torch.constant.none
    %float1.000000e00 = torch.constant.float 1.000000e+00
    %true = torch.constant.bool true
    %int-1 = torch.constant.int -1
    %0 = torch.vtensor.literal(dense<1.000000e-01> : tensor<16xf32>) : !torch.vtensor<[16],f32>
    %1 = torch.vtensor.literal(dense<1.000000e-01> : tensor<16x32xf32>) : !torch.vtensor<[16,32],f32>
    %str = torch.constant.str "none"
    %int32 = torch.constant.int 32
    %2 = torch.vtensor.literal(dense<1.000000e-01> : tensor<32xf32>) : !torch.vtensor<[32],f32>
    %int1 = torch.constant.int 1
    %3 = torch.vtensor.literal(dense<1.000000e-01> : tensor<32x16xf32>) : !torch.vtensor<[32,16],f32>
    %int16 = torch.constant.int 16
    %int5 = torch.constant.int 5
    %int0 = torch.constant.int 0
    %4 = torch.symbolic_int "s77" {min_val = 1, max_val = 8} : !torch.int
    torch.bind_symbolic_shape %arg0, [%4], affine_map<()[s0] -> (s0, 5, 16)> : !torch.vtensor<[?,5,16],f32>
    %5 = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,5,16],f32>, !torch.int -> !torch.int
    %6 = torch.aten.mul.int %5, %int5 : !torch.int, !torch.int -> !torch.int
    %7 = torch.prim.ListConstruct %6, %int16 : (!torch.int, !torch.int) -> !torch.list<int>
    %8 = torch.aten.view %arg0, %7 : !torch.vtensor<[?,5,16],f32>, !torch.list<int> -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %8, [%4], affine_map<()[s0] -> (s0 * 5, 16)> : !torch.vtensor<[?,16],f32>
    %9 = torch.prim.ListConstruct %int1, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
    %10 = torch.aten.permute %3, %9 : !torch.vtensor<[32,16],f32>, !torch.list<int> -> !torch.vtensor<[16,32],f32>
    %11 = torch.aten.mm %8, %10 : !torch.vtensor<[?,16],f32>, !torch.vtensor<[16,32],f32> -> !torch.vtensor<[?,32],f32>
    torch.bind_symbolic_shape %11, [%4], affine_map<()[s0] -> (s0 * 5, 32)> : !torch.vtensor<[?,32],f32>
    %12 = torch.aten.mul.Scalar %11, %int1 : !torch.vtensor<[?,32],f32>, !torch.int -> !torch.vtensor<[?,32],f32>
    torch.bind_symbolic_shape %12, [%4], affine_map<()[s0] -> (s0 * 5, 32)> : !torch.vtensor<[?,32],f32>
    %13 = torch.prim.ListConstruct %6, %int32 : (!torch.int, !torch.int) -> !torch.list<int>
    %14 = torch.aten.broadcast_to %2, %13 : !torch.vtensor<[32],f32>, !torch.list<int> -> !torch.vtensor<[?,32],f32>
    torch.bind_symbolic_shape %14, [%4], affine_map<()[s0] -> (s0 * 5, 32)> : !torch.vtensor<[?,32],f32>
    %15 = torch.aten.mul.Scalar %14, %int1 : !torch.vtensor<[?,32],f32>, !torch.int -> !torch.vtensor<[?,32],f32>
    torch.bind_symbolic_shape %15, [%4], affine_map<()[s0] -> (s0 * 5, 32)> : !torch.vtensor<[?,32],f32>
    %16 = torch.aten.add.Tensor %12, %15, %int1 : !torch.vtensor<[?,32],f32>, !torch.vtensor<[?,32],f32>, !torch.int -> !torch.vtensor<[?,32],f32>
    torch.bind_symbolic_shape %16, [%4], affine_map<()[s0] -> (s0 * 5, 32)> : !torch.vtensor<[?,32],f32>
    %17 = torch.prim.ListConstruct %5, %int5, %int32 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %18 = torch.aten.view %16, %17 : !torch.vtensor<[?,32],f32>, !torch.list<int> -> !torch.vtensor<[?,5,32],f32>
    torch.bind_symbolic_shape %18, [%4], affine_map<()[s0] -> (s0, 5, 32)> : !torch.vtensor<[?,5,32],f32>
    %19 = torch.aten.gelu %18, %str : !torch.vtensor<[?,5,32],f32>, !torch.str -> !torch.vtensor<[?,5,32],f32>
    torch.bind_symbolic_shape %19, [%4], affine_map<()[s0] -> (s0, 5, 32)> : !torch.vtensor<[?,5,32],f32>
    %20 = torch.prim.ListConstruct %6, %int32 : (!torch.int, !torch.int) -> !torch.list<int>
    %21 = torch.aten.view %19, %20 : !torch.vtensor<[?,5,32],f32>, !torch.list<int> -> !torch.vtensor<[?,32],f32>
    torch.bind_symbolic_shape %21, [%4], affine_map<()[s0] -> (s0 * 5, 32)> : !torch.vtensor<[?,32],f32>
    %22 = torch.prim.ListConstruct %int1, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
    %23 = torch.aten.permute %1, %22 : !torch.vtensor<[16,32],f32>, !torch.list<int> -> !torch.vtensor<[32,16],f32>
    %24 = torch.aten.mm %21, %23 : !torch.vtensor<[?,32],f32>, !torch.vtensor<[32,16],f32> -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %24, [%4], affine_map<()[s0] -> (s0 * 5, 16)> : !torch.vtensor<[?,16],f32>
    %25 = torch.aten.mul.Scalar %24, %int1 : !torch.vtensor<[?,16],f32>, !torch.int -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %25, [%4], affine_map<()[s0] -> (s0 * 5, 16)> : !torch.vtensor<[?,16],f32>
    %26 = torch.prim.ListConstruct %6, %int16 : (!torch.int, !torch.int) -> !torch.list<int>
    %27 = torch.aten.broadcast_to %0, %26 : !torch.vtensor<[16],f32>, !torch.list<int> -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %27, [%4], affine_map<()[s0] -> (s0 * 5, 16)> : !torch.vtensor<[?,16],f32>
    %28 = torch.aten.mul.Scalar %27, %int1 : !torch.vtensor<[?,16],f32>, !torch.int -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %28, [%4], affine_map<()[s0] -> (s0 * 5, 16)> : !torch.vtensor<[?,16],f32>
    %29 = torch.aten.add.Tensor %25, %28, %int1 : !torch.vtensor<[?,16],f32>, !torch.vtensor<[?,16],f32>, !torch.int -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %29, [%4], affine_map<()[s0] -> (s0 * 5, 16)> : !torch.vtensor<[?,16],f32>
    %30 = torch.prim.ListConstruct %5, %int5, %int16 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %31 = torch.aten.view %29, %30 : !torch.vtensor<[?,16],f32>, !torch.list<int> -> !torch.vtensor<[?,5,16],f32>
    torch.bind_symbolic_shape %31, [%4], affine_map<()[s0] -> (s0, 5, 16)> : !torch.vtensor<[?,5,16],f32>
    %32 = torch.aten.add.Tensor %arg0, %31, %int1 : !torch.vtensor<[?,5,16],f32>, !torch.vtensor<[?,5,16],f32>, !torch.int -> !torch.vtensor<[?,5,16],f32>
    torch.bind_symbolic_shape %32, [%4], affine_map<()[s0] -> (s0, 5, 16)> : !torch.vtensor<[?,5,16],f32>
    %values, %indices = torch.aten.max.dim %32, %int-1, %true : !torch.vtensor<[?,5,16],f32>, !torch.int, !torch.bool -> !torch.vtensor<[?,5,1],f32>, !torch.vtensor<[?,5,1],si64>
    %33 = torch.aten.sub.Tensor %32, %values, %float1.000000e00 : !torch.vtensor<[?,5,16],f32>, !torch.vtensor<[?,5,1],f32>, !torch.float -> !torch.vtensor<[?,5,16],f32>
    %34 = torch.aten.exp %33 : !torch.vtensor<[?,5,16],f32> -> !torch.vtensor<[?,5,16],f32>
    %35 = torch.prim.ListConstruct %int-1 : (!torch.int) -> !torch.list<int>
    %36 = torch.aten.sum.dim_IntList %34, %35, %true, %none : !torch.vtensor<[?,5,16],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[?,5,1],f32>
    %37 = torch.aten.div.Tensor %34, %36 : !torch.vtensor<[?,5,16],f32>, !torch.vtensor<[?,5,1],f32> -> !torch.vtensor<[?,5,16],f32>
    torch.bind_symbolic_shape %37, [%4], affine_map<()[s0] -> (s0, 5, 16)> : !torch.vtensor<[?,5,16],f32>
    return %37 : !torch.vtensor<[?,5,16],f32>
  }
}
