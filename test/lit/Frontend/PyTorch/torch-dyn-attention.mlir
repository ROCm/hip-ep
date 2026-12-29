// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A causal attention block of a torch.export program with a dynamic batch and
// sequence length. The projections and head split lower as dynamic views, and
// the causal mask is built at run time from the two sequence lengths: the lower
// triangle of an all-ones matrix.

// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK-SAME: tensor<?x?x16xf32>) -> tensor<?x?x16xf32>
// CHECK: hip.matmul([[CTX]]) ins({{.*}} : tensor<?x16xf32>, tensor<16x16xf32>) outs({{.*}} : tensor<?x16xf32>)
// CHECK: hip.transpose([[CTX]]) ins({{.*}} : tensor<?x?x2x8xf32>) outs({{.*}} : tensor<?x2x?x8xf32>)
// CHECK: hip.expand([[CTX]]) ins({{.*}}, {{.*}} : tensor<f32>, tensor<2xi64>) outs({{.*}} : tensor<?x?xf32>)
// CHECK: hip.trilu([[CTX]]) ins({{.*}} : tensor<?x?xf32>) outs({{.*}} : tensor<?x?xf32>) {upper = 0 : si64}
// CHECK: hip.equal([[CTX]]) ins({{.*}} : tensor<?x?xf32>, tensor<f32>) outs({{.*}} : tensor<?x?xi1>)
// CHECK: hip.matmul([[CTX]]) ins({{.*}} : tensor<?x2x?x8xf32>, tensor<?x2x?x8xf32>) outs({{.*}} : tensor<?x2x?x?xf32>) {transB = 1 : i64}
// CHECK: hip.where([[CTX]]) ins({{.*}} : tensor<?x?xi1>, tensor<f32>, tensor<f32>) outs({{.*}} : tensor<?x?xf32>)
// CHECK: hip.add([[CTX]]) ins({{.*}} : tensor<?x2x?x?xf32>, tensor<?x?xf32>) outs({{.*}} : tensor<?x2x?x?xf32>)
// CHECK: hip.matmul([[CTX]]) ins({{.*}} : tensor<?x2x?x?xf32>, tensor<?x2x?x8xf32>) outs({{.*}} : tensor<?x2x?x8xf32>)
// CHECK: return {{.*}} : tensor<?x?x16xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%arg0: !torch.vtensor<[?,?,16],f32>) -> !torch.vtensor<[?,?,16],f32> {
    %false = torch.constant.bool false
    %true = torch.constant.bool true
    %float0.000000e00 = torch.constant.float 0.000000e+00
    %none = torch.constant.none
    %0 = torch.vtensor.literal(dense<1.000000e-01> : tensor<16x16xf32>) : !torch.vtensor<[16,16],f32>
    %1 = torch.vtensor.literal(dense<1.000000e-01> : tensor<16x16xf32>) : !torch.vtensor<[16,16],f32>
    %int3 = torch.constant.int 3
    %int8 = torch.constant.int 8
    %int2 = torch.constant.int 2
    %int16 = torch.constant.int 16
    %2 = torch.vtensor.literal(dense<1.000000e-01> : tensor<16x16xf32>) : !torch.vtensor<[16,16],f32>
    %int1 = torch.constant.int 1
    %int0 = torch.constant.int 0
    %3 = torch.symbolic_int "s77" {min_val = 1, max_val = 8} : !torch.int
    %4 = torch.symbolic_int "s27" {min_val = 2, max_val = 64} : !torch.int
    torch.bind_symbolic_shape %arg0, [%4, %3], affine_map<()[s0, s1] -> (s1, s0, 16)> : !torch.vtensor<[?,?,16],f32>
    %5 = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,?,16],f32>, !torch.int -> !torch.int
    %6 = torch.aten.size.int %arg0, %int1 : !torch.vtensor<[?,?,16],f32>, !torch.int -> !torch.int
    %7 = torch.prim.ListConstruct %int1, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
    %8 = torch.aten.permute %2, %7 : !torch.vtensor<[16,16],f32>, !torch.list<int> -> !torch.vtensor<[16,16],f32>
    %9 = torch.aten.mul.int %5, %6 : !torch.int, !torch.int -> !torch.int
    %10 = torch.prim.ListConstruct %9, %int16 : (!torch.int, !torch.int) -> !torch.list<int>
    %11 = torch.aten.view %arg0, %10 : !torch.vtensor<[?,?,16],f32>, !torch.list<int> -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %11, [%4, %3], affine_map<()[s0, s1] -> (s0 * s1, 16)> : !torch.vtensor<[?,16],f32>
    %12 = torch.aten.mm %11, %8 : !torch.vtensor<[?,16],f32>, !torch.vtensor<[16,16],f32> -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %12, [%4, %3], affine_map<()[s0, s1] -> (s0 * s1, 16)> : !torch.vtensor<[?,16],f32>
    %13 = torch.prim.ListConstruct %5, %6, %int16 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %14 = torch.aten.view %12, %13 : !torch.vtensor<[?,16],f32>, !torch.list<int> -> !torch.vtensor<[?,?,16],f32>
    torch.bind_symbolic_shape %14, [%4, %3], affine_map<()[s0, s1] -> (s1, s0, 16)> : !torch.vtensor<[?,?,16],f32>
    %15 = torch.prim.ListConstruct %5, %6, %int2, %int8 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %16 = torch.aten.view %14, %15 : !torch.vtensor<[?,?,16],f32>, !torch.list<int> -> !torch.vtensor<[?,?,2,8],f32>
    torch.bind_symbolic_shape %16, [%4, %3], affine_map<()[s0, s1] -> (s1, s0, 2, 8)> : !torch.vtensor<[?,?,2,8],f32>
    %17 = torch.prim.ListConstruct %int0, %int2, %int1, %int3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %18 = torch.aten.permute %16, %17 : !torch.vtensor<[?,?,2,8],f32>, !torch.list<int> -> !torch.vtensor<[?,2,?,8],f32>
    torch.bind_symbolic_shape %18, [%4, %3], affine_map<()[s0, s1] -> (s1, 2, s0, 8)> : !torch.vtensor<[?,2,?,8],f32>
    %19 = torch.prim.ListConstruct %int1, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
    %20 = torch.aten.permute %1, %19 : !torch.vtensor<[16,16],f32>, !torch.list<int> -> !torch.vtensor<[16,16],f32>
    %21 = torch.prim.ListConstruct %9, %int16 : (!torch.int, !torch.int) -> !torch.list<int>
    %22 = torch.aten.view %arg0, %21 : !torch.vtensor<[?,?,16],f32>, !torch.list<int> -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %22, [%4, %3], affine_map<()[s0, s1] -> (s0 * s1, 16)> : !torch.vtensor<[?,16],f32>
    %23 = torch.aten.mm %22, %20 : !torch.vtensor<[?,16],f32>, !torch.vtensor<[16,16],f32> -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %23, [%4, %3], affine_map<()[s0, s1] -> (s0 * s1, 16)> : !torch.vtensor<[?,16],f32>
    %24 = torch.prim.ListConstruct %5, %6, %int16 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %25 = torch.aten.view %23, %24 : !torch.vtensor<[?,16],f32>, !torch.list<int> -> !torch.vtensor<[?,?,16],f32>
    torch.bind_symbolic_shape %25, [%4, %3], affine_map<()[s0, s1] -> (s1, s0, 16)> : !torch.vtensor<[?,?,16],f32>
    %26 = torch.prim.ListConstruct %5, %6, %int2, %int8 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %27 = torch.aten.view %25, %26 : !torch.vtensor<[?,?,16],f32>, !torch.list<int> -> !torch.vtensor<[?,?,2,8],f32>
    torch.bind_symbolic_shape %27, [%4, %3], affine_map<()[s0, s1] -> (s1, s0, 2, 8)> : !torch.vtensor<[?,?,2,8],f32>
    %28 = torch.prim.ListConstruct %int0, %int2, %int1, %int3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %29 = torch.aten.permute %27, %28 : !torch.vtensor<[?,?,2,8],f32>, !torch.list<int> -> !torch.vtensor<[?,2,?,8],f32>
    torch.bind_symbolic_shape %29, [%4, %3], affine_map<()[s0, s1] -> (s1, 2, s0, 8)> : !torch.vtensor<[?,2,?,8],f32>
    %30 = torch.prim.ListConstruct %int1, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
    %31 = torch.aten.permute %0, %30 : !torch.vtensor<[16,16],f32>, !torch.list<int> -> !torch.vtensor<[16,16],f32>
    %32 = torch.prim.ListConstruct %9, %int16 : (!torch.int, !torch.int) -> !torch.list<int>
    %33 = torch.aten.view %arg0, %32 : !torch.vtensor<[?,?,16],f32>, !torch.list<int> -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %33, [%4, %3], affine_map<()[s0, s1] -> (s0 * s1, 16)> : !torch.vtensor<[?,16],f32>
    %34 = torch.aten.mm %33, %31 : !torch.vtensor<[?,16],f32>, !torch.vtensor<[16,16],f32> -> !torch.vtensor<[?,16],f32>
    torch.bind_symbolic_shape %34, [%4, %3], affine_map<()[s0, s1] -> (s0 * s1, 16)> : !torch.vtensor<[?,16],f32>
    %35 = torch.prim.ListConstruct %5, %6, %int16 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %36 = torch.aten.view %34, %35 : !torch.vtensor<[?,16],f32>, !torch.list<int> -> !torch.vtensor<[?,?,16],f32>
    torch.bind_symbolic_shape %36, [%4, %3], affine_map<()[s0, s1] -> (s1, s0, 16)> : !torch.vtensor<[?,?,16],f32>
    %37 = torch.prim.ListConstruct %5, %6, %int2, %int8 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %38 = torch.aten.view %36, %37 : !torch.vtensor<[?,?,16],f32>, !torch.list<int> -> !torch.vtensor<[?,?,2,8],f32>
    torch.bind_symbolic_shape %38, [%4, %3], affine_map<()[s0, s1] -> (s1, s0, 2, 8)> : !torch.vtensor<[?,?,2,8],f32>
    %39 = torch.prim.ListConstruct %int0, %int2, %int1, %int3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %40 = torch.aten.permute %38, %39 : !torch.vtensor<[?,?,2,8],f32>, !torch.list<int> -> !torch.vtensor<[?,2,?,8],f32>
    torch.bind_symbolic_shape %40, [%4, %3], affine_map<()[s0, s1] -> (s1, 2, s0, 8)> : !torch.vtensor<[?,2,?,8],f32>
    %41 = torch.aten.scaled_dot_product_attention %18, %29, %40, %none, %float0.000000e00, %true, %none, %false : !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[?,2,?,8],f32>
    torch.bind_symbolic_shape %41, [%4, %3], affine_map<()[s0, s1] -> (s1, 2, s0, 8)> : !torch.vtensor<[?,2,?,8],f32>
    %42 = torch.prim.ListConstruct %int0, %int2, %int1, %int3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %43 = torch.aten.permute %41, %42 : !torch.vtensor<[?,2,?,8],f32>, !torch.list<int> -> !torch.vtensor<[?,?,2,8],f32>
    torch.bind_symbolic_shape %43, [%4, %3], affine_map<()[s0, s1] -> (s1, s0, 2, 8)> : !torch.vtensor<[?,?,2,8],f32>
    %44 = torch.prim.ListConstruct %5, %6, %int16 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %45 = torch.aten.view %43, %44 : !torch.vtensor<[?,?,2,8],f32>, !torch.list<int> -> !torch.vtensor<[?,?,16],f32>
    torch.bind_symbolic_shape %45, [%4, %3], affine_map<()[s0, s1] -> (s1, s0, 16)> : !torch.vtensor<[?,?,16],f32>
    return %45 : !torch.vtensor<[?,?,16],f32>
  }
}
