// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s | FileCheck %s

// A single-token decode step keeps Linear and scaled dot-product attention as
// whole Torch operations rather than their decompositions.

// CHECK-LABEL: func.func @main
// CHECK: torch.aten.linear
// CHECK: torch.aten.scaled_dot_product_attention

module {
  func.func @main(%arg0: !torch.vtensor<[16,16],f32>, %arg1: !torch.vtensor<[1,1,16],f32>, %arg2: !torch.vtensor<[16,16],f32>, %arg3: !torch.vtensor<[16,16],f32>, %arg4: !torch.vtensor<[4],si64>, %arg5: !torch.vtensor<[1],si64>, %arg6: !torch.vtensor<[1,2,4,8],f32>, %arg7: !torch.vtensor<[1,2,4,8],f32>, %arg8: !torch.vtensor<[32,16],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>) {
    %int16 = torch.constant.int 16
    %false = torch.constant.bool false
    %float0.000000e00 = torch.constant.float 0.000000e+00
    %int4 = torch.constant.int 4
    %int3 = torch.constant.int 3
    %int0 = torch.constant.int 0
    %int8 = torch.constant.int 8
    %int2 = torch.constant.int 2
    %int1 = torch.constant.int 1
    %none = torch.constant.none
    %0 = torch.aten.linear %arg1, %arg0, %none : !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[16,16],f32>, !torch.none -> !torch.vtensor<[1,1,16],f32>
    %1 = torch.prim.ListConstruct %int1, %int1, %int2, %int8 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %2 = torch.aten.view %0, %1 : !torch.vtensor<[1,1,16],f32>, !torch.list<int> -> !torch.vtensor<[1,1,2,8],f32>
    %3 = torch.prim.ListConstruct %int0, %int2, %int1, %int3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %4 = torch.aten.permute %2, %3 : !torch.vtensor<[1,1,2,8],f32>, !torch.list<int> -> !torch.vtensor<[1,2,1,8],f32>
    %5 = torch.aten.linear %arg1, %arg2, %none : !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[16,16],f32>, !torch.none -> !torch.vtensor<[1,1,16],f32>
    %6 = torch.prim.ListConstruct %int1, %int1, %int2, %int8 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %7 = torch.aten.view %5, %6 : !torch.vtensor<[1,1,16],f32>, !torch.list<int> -> !torch.vtensor<[1,1,2,8],f32>
    %8 = torch.prim.ListConstruct %int0, %int2, %int1, %int3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %9 = torch.aten.permute %7, %8 : !torch.vtensor<[1,1,2,8],f32>, !torch.list<int> -> !torch.vtensor<[1,2,1,8],f32>
    %10 = torch.aten.linear %arg1, %arg3, %none : !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[16,16],f32>, !torch.none -> !torch.vtensor<[1,1,16],f32>
    %11 = torch.prim.ListConstruct %int1, %int1, %int2, %int8 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %12 = torch.aten.view %10, %11 : !torch.vtensor<[1,1,16],f32>, !torch.list<int> -> !torch.vtensor<[1,1,2,8],f32>
    %13 = torch.prim.ListConstruct %int0, %int2, %int1, %int3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %14 = torch.aten.permute %12, %13 : !torch.vtensor<[1,1,2,8],f32>, !torch.list<int> -> !torch.vtensor<[1,2,1,8],f32>
    %15 = torch.aten.eq.Tensor %arg4, %arg5 : !torch.vtensor<[4],si64>, !torch.vtensor<[1],si64> -> !torch.vtensor<[4],i1>
    %16 = torch.prim.ListConstruct %int1, %int1, %int4, %int1 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %17 = torch.aten.view %15, %16 : !torch.vtensor<[4],i1>, !torch.list<int> -> !torch.vtensor<[1,1,4,1],i1>
    %18 = torch.aten.where.self %17, %9, %arg6 : !torch.vtensor<[1,1,4,1],i1>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,4,8],f32> -> !torch.vtensor<[1,2,4,8],f32>
    %19 = torch.aten.where.self %17, %14, %arg7 : !torch.vtensor<[1,1,4,1],i1>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,4,8],f32> -> !torch.vtensor<[1,2,4,8],f32>
    %20 = torch.aten.le.Tensor %arg4, %arg5 : !torch.vtensor<[4],si64>, !torch.vtensor<[1],si64> -> !torch.vtensor<[4],i1>
    %21 = torch.prim.ListConstruct %int1, %int1, %int1, %int4 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %22 = torch.aten.view %20, %21 : !torch.vtensor<[4],i1>, !torch.list<int> -> !torch.vtensor<[1,1,1,4],i1>
    %23 = torch.aten.scaled_dot_product_attention %4, %18, %19, %22, %float0.000000e00, %false, %none, %false : !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,1,1,4],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,2,1,8],f32>
    %24 = torch.prim.ListConstruct %int0, %int2, %int1, %int3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %25 = torch.aten.permute %23, %24 : !torch.vtensor<[1,2,1,8],f32>, !torch.list<int> -> !torch.vtensor<[1,1,2,8],f32>
    %26 = torch.prim.ListConstruct %int1, %int1, %int16 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %27 = torch.aten.view %25, %26 : !torch.vtensor<[1,1,2,8],f32>, !torch.list<int> -> !torch.vtensor<[1,1,16],f32>
    %28 = torch.aten.linear %27, %arg8, %none : !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[32,16],f32>, !torch.none -> !torch.vtensor<[1,1,32],f32>
    return %28, %18, %19 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>
  }
}
