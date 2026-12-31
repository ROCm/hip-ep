// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// where with a Python scalar is one hip.where, which broadcasts the rank-0
// tensor. The graphs are the attention masks of exported models.

// GPT-Neo, from the padding mask to the first attention scores.
// CHECK-LABEL: func.func @gpt_neo_causal_mask(
// CHECK: %[[ALLOWED:.*]] = hip.and({{.*}} : tensor<1x1x128x128xi1>
// CHECK-NOT: hip.not
// CHECK: %[[LOWEST:.*]] = hip.constant {value = dense<-3.40282347E+38> : tensor<f32>} : tensor<f32>
// CHECK-NOT: hip.not
// CHECK: %[[MASK:.*]] = hip.where({{.*}}) ins(%{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %[[LOWEST]] : tensor<1x1x128x128xi1>, tensor<f32>, tensor<f32>) outs({{.*}} : tensor<1x1x128x128xf32>)
// CHECK: hip.add({{.*}}%[[MASK]]
// CHECK-NOT: torch.
func.func @gpt_neo_causal_mask(%arg1: !torch.vtensor<[1,128],si64>, %66: !torch.vtensor<[1,12,128,128],f32>) -> !torch.vtensor<[1,12,128,128],f32> {
  %int11 = torch.constant.int 11
  %none_8 = torch.constant.none
  %cpu_9 = torch.constant.device "cuda:0"
  %none_10 = torch.constant.none
  %false_11 = torch.constant.bool false
  %none_12 = torch.constant.none
  %5 = torch.aten._to_copy %arg1, %int11, %none_8, %cpu_9, %none_10, %false_11, %none_12 : !torch.vtensor<[1,128],si64>, !torch.int, !torch.none, !torch.Device, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[1,128],i1>
  %int1_13 = torch.constant.int 1
  %none_14 = torch.constant.none
  %none_15 = torch.constant.none
  %cpu_16 = torch.constant.device "cuda:0"
  %false_17 = torch.constant.bool false
  %6 = torch.aten.arange %int1_13, %none_14, %none_15, %cpu_16, %false_17 : !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[1],si64>
  %int128_18 = torch.constant.int 128
  %none_19 = torch.constant.none
  %none_20 = torch.constant.none
  %cpu_21 = torch.constant.device "cuda:0"
  %false_22 = torch.constant.bool false
  %7 = torch.aten.arange %int128_18, %none_19, %none_20, %cpu_21, %false_22 : !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[128],si64>
  %int0_23 = torch.constant.int 0
  %int1_24 = torch.constant.int 1
  %8 = torch.aten.add.Scalar %7, %int0_23, %int1_24 : !torch.vtensor<[128],si64>, !torch.int, !torch.int -> !torch.vtensor<[128],si64>
  %int128_25 = torch.constant.int 128
  %none_26 = torch.constant.none
  %none_27 = torch.constant.none
  %cpu_28 = torch.constant.device "cuda:0"
  %false_29 = torch.constant.bool false
  %9 = torch.aten.arange %int128_25, %none_26, %none_27, %cpu_28, %false_29 : !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[128],si64>
  %int0_30 = torch.constant.int 0
  %int1_31 = torch.constant.int 1
  %10 = torch.aten.add.Scalar %9, %int0_30, %int1_31 : !torch.vtensor<[128],si64>, !torch.int, !torch.int -> !torch.vtensor<[128],si64>
  %int1_32 = torch.constant.int 1
  %11 = torch.aten.unsqueeze %6, %int1_32 : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1,1],si64>
  %int2 = torch.constant.int 2
  %12 = torch.aten.unsqueeze %11, %int2 : !torch.vtensor<[1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1],si64>
  %int3 = torch.constant.int 3
  %13 = torch.aten.unsqueeze %12, %int3 : !torch.vtensor<[1,1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1,1],si64>
  %int0_33 = torch.constant.int 0
  %14 = torch.aten.unsqueeze %8, %int0_33 : !torch.vtensor<[128],si64>, !torch.int -> !torch.vtensor<[1,128],si64>
  %int1_34 = torch.constant.int 1
  %15 = torch.aten.unsqueeze %14, %int1_34 : !torch.vtensor<[1,128],si64>, !torch.int -> !torch.vtensor<[1,1,128],si64>
  %int3_35 = torch.constant.int 3
  %16 = torch.aten.unsqueeze %15, %int3_35 : !torch.vtensor<[1,1,128],si64>, !torch.int -> !torch.vtensor<[1,1,128,1],si64>
  %int0_36 = torch.constant.int 0
  %17 = torch.aten.unsqueeze %10, %int0_36 : !torch.vtensor<[128],si64>, !torch.int -> !torch.vtensor<[1,128],si64>
  %int1_37 = torch.constant.int 1
  %18 = torch.aten.unsqueeze %17, %int1_37 : !torch.vtensor<[1,128],si64>, !torch.int -> !torch.vtensor<[1,1,128],si64>
  %int2_38 = torch.constant.int 2
  %19 = torch.aten.unsqueeze %18, %int2_38 : !torch.vtensor<[1,1,128],si64>, !torch.int -> !torch.vtensor<[1,1,1,128],si64>
  %20 = torch.prim.ListConstruct  : () -> !torch.list<int>
  %int11_39 = torch.constant.int 11
  %none_40 = torch.constant.none
  %none_41 = torch.constant.none
  %false_42 = torch.constant.bool false
  %21 = torch.aten.new_ones %16, %20, %int11_39, %none_40, %none_41, %false_42 : !torch.vtensor<[1,1,128,1],si64>, !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[],i1>
  %22 = torch.aten.le.Tensor %19, %16 : !torch.vtensor<[1,1,1,128],si64>, !torch.vtensor<[1,1,128,1],si64> -> !torch.vtensor<[1,1,128,128],i1>
  %23 = torch.aten.__and__.Tensor %21, %22 : !torch.vtensor<[],i1>, !torch.vtensor<[1,1,128,128],i1> -> !torch.vtensor<[1,1,128,128],i1>
  %24 = torch.prim.ListConstruct %13, %19 : (!torch.vtensor<[1,1,1,1],si64>, !torch.vtensor<[1,1,1,128],si64>) -> !torch.list<optional<vtensor>>
  %25 = torch.aten.index.Tensor %5, %24 : !torch.vtensor<[1,128],i1>, !torch.list<optional<vtensor>> -> !torch.vtensor<[1,1,1,128],i1>
  %26 = torch.aten.__and__.Tensor %23, %25 : !torch.vtensor<[1,1,128,128],i1>, !torch.vtensor<[1,1,1,128],i1> -> !torch.vtensor<[1,1,128,128],i1>
  %int1_53 = torch.constant.int 1
  %int-1_54 = torch.constant.int -1
  %int128_55 = torch.constant.int 128
  %int128_56 = torch.constant.int 128
  %27 = torch.prim.ListConstruct %int1_53, %int-1_54, %int128_55, %int128_56 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %false_57 = torch.constant.bool false
  %28 = torch.aten.expand %26, %27, %false_57 : !torch.vtensor<[1,1,128,128],i1>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,128,128],i1>
  %29 = torch.prim.ListConstruct  : () -> !torch.list<int>
  %int6 = torch.constant.int 6
  %none_58 = torch.constant.none
  %cpu_59 = torch.constant.device "cuda:0"
  %false_60 = torch.constant.bool false
  %30 = torch.aten.zeros %29, %int6, %none_58, %cpu_59, %false_60 : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[],f32>
  %float-3.402820e38 = torch.constant.float -3.4028234663852886E+38
  %31 = torch.aten.where.ScalarOther %28, %30, %float-3.402820e38 : !torch.vtensor<[1,1,128,128],i1>, !torch.vtensor<[],f32>, !torch.float -> !torch.vtensor<[1,1,128,128],f32>
  %int1_113 = torch.constant.int 1
  %67 = torch.aten.add.Tensor %66, %31, %int1_113 : !torch.vtensor<[1,12,128,128],f32>, !torch.vtensor<[1,1,128,128],f32>, !torch.int -> !torch.vtensor<[1,12,128,128],f32>
  return %67 : !torch.vtensor<[1,12,128,128],f32>
}

// -----

// Table Transformer cross attention: 15 queries over 625 image positions.
// CHECK-LABEL: func.func @table_transformer_cross_mask(
// CHECK-NOT: hip.not
// CHECK: %[[LOWEST:.*]] = hip.constant {value = dense<-3.40282347E+38> : tensor<f32>} : tensor<f32>
// CHECK: %[[MASK:.*]] = hip.where({{.*}}) ins(%{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %[[LOWEST]] : tensor<1x1x15x625xi1>, tensor<f32>, tensor<f32>) outs({{.*}} : tensor<1x1x15x625xf32>)
// CHECK: hip.add({{.*}}%[[MASK]]
// CHECK-NOT: torch.
func.func @table_transformer_cross_mask(%1173: !torch.vtensor<[1,1,15,1],i1>, %1175: !torch.vtensor<[1,1,1,625],i1>, %1268: !torch.vtensor<[1,8,15,625],f32>) -> !torch.vtensor<[1,8,15,625],f32> {
  %1176 = torch.aten.__and__.Tensor %1173, %1175 : !torch.vtensor<[1,1,15,1],i1>, !torch.vtensor<[1,1,1,625],i1> -> !torch.vtensor<[1,1,15,625],i1>
  %int1_1486 = torch.constant.int 1
  %int-1_1487 = torch.constant.int -1
  %int15_1488 = torch.constant.int 15
  %int625_1489 = torch.constant.int 625
  %1177 = torch.prim.ListConstruct %int1_1486, %int-1_1487, %int15_1488, %int625_1489 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %false_1490 = torch.constant.bool false
  %1178 = torch.aten.expand %1176, %1177, %false_1490 : !torch.vtensor<[1,1,15,625],i1>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,15,625],i1>
  %1179 = torch.prim.ListConstruct  : () -> !torch.list<int>
  %int6_1491 = torch.constant.int 6
  %none_1492 = torch.constant.none
  %cpu_1493 = torch.constant.device "cuda:0"
  %false_1494 = torch.constant.bool false
  %1180 = torch.aten.zeros %1179, %int6_1491, %none_1492, %cpu_1493, %false_1494 : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[],f32>
  %float-3.402820e38_1495 = torch.constant.float -3.4028234663852886E+38
  %1181 = torch.aten.where.ScalarOther %1178, %1180, %float-3.402820e38_1495 : !torch.vtensor<[1,1,15,625],i1>, !torch.vtensor<[],f32>, !torch.float -> !torch.vtensor<[1,1,15,625],f32>
  %int1_1590 = torch.constant.int 1
  %1269 = torch.aten.add.Tensor %1268, %1181, %int1_1590 : !torch.vtensor<[1,8,15,625],f32>, !torch.vtensor<[1,1,15,625],f32>, !torch.int -> !torch.vtensor<[1,8,15,625],f32>
  return %1269 : !torch.vtensor<[1,8,15,625],f32>
}

// -----

// The importer writes the Python scalar True as aten.Int.bool.
// CHECK-LABEL: func.func @bool_scalar(
// CHECK: %[[ONE:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.where({{.*}}, %[[ONE]] : tensor<2x8xi1>, tensor<2x8xf32>, tensor<f32>)
func.func @bool_scalar(%mask: !torch.vtensor<[2,8],i1>, %x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %true = torch.constant.bool true
  %one = torch.aten.Int.bool %true : !torch.bool -> !torch.int
  %r = torch.aten.where.ScalarOther %mask, %x, %one : !torch.vtensor<[2,8],i1>, !torch.vtensor<[2,8],f32>, !torch.int -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

// -----

// Unlike FP32, FP16 overflows to infinity in PyTorch.
// CHECK-LABEL: func.func @half_overflow(
// CHECK: %[[INF:.*]] = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
// CHECK: hip.where({{.*}}, %[[INF]] : tensor<2x8xi1>, tensor<2x8xf16>, tensor<f16>)
func.func @half_overflow(%mask: !torch.vtensor<[2,8],i1>, %x: !torch.vtensor<[2,8],f16>) -> !torch.vtensor<[2,8],f16> {
  %lowest = torch.constant.float -3.4028234663852886E+38
  %r = torch.aten.where.ScalarOther %mask, %x, %lowest : !torch.vtensor<[2,8],i1>, !torch.vtensor<[2,8],f16>, !torch.float -> !torch.vtensor<[2,8],f16>
  return %r : !torch.vtensor<[2,8],f16>
}
