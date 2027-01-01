// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Each grid of meshgrid is its input, lifted to the axis along which it varies,
// and one hip.expand. In a square grid a wrong axis keeps the shape, so the
// lifted shapes are checked.

// BEiT relative positions.
// CHECK-LABEL: func.func @beit_positions(
// CHECK: %[[H:.*]] = hip.range
// CHECK: %[[W:.*]] = hip.range
// CHECK: %[[HL:.*]] = tensor.expand_shape %[[H]] {{.*}} : tensor<14xi64> into tensor<14x1xi64>
// CHECK: %[[HG:.*]] = hip.expand({{.*}}) ins(%[[HL]], {{.*}}) outs({{.*}} : tensor<14x14xi64>)
// CHECK: %[[WL:.*]] = tensor.expand_shape %[[W]] {{.*}} : tensor<14xi64> into tensor<1x14xi64>
// CHECK: %[[WG:.*]] = hip.expand({{.*}}) ins(%[[WL]], {{.*}}) outs({{.*}} : tensor<14x14xi64>)
// CHECK-NOT: hip.transpose
// CHECK: %[[HS:.*]] = tensor.expand_shape %[[HG]]
// CHECK: %[[WS:.*]] = tensor.expand_shape %[[WG]]
// CHECK: hip.concat({{.*}}) ins(%[[HS]], %[[WS]] :
// CHECK-NOT: torch.
func.func @beit_positions() -> !torch.vtensor<[2,196],si64> {
  %int14 = torch.constant.int 14
  %none_46 = torch.constant.none
  %none_47 = torch.constant.none
  %cpu_48 = torch.constant.device "cuda:0"
  %false_49 = torch.constant.bool false
  %39 = torch.aten.arange %int14, %none_46, %none_47, %cpu_48, %false_49 : !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[14],si64>
  %int14_50 = torch.constant.int 14
  %none_51 = torch.constant.none
  %none_52 = torch.constant.none
  %cpu_53 = torch.constant.device "cuda:0"
  %false_54 = torch.constant.bool false
  %40 = torch.aten.arange %int14_50, %none_51, %none_52, %cpu_53, %false_54 : !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[14],si64>
  %41 = torch.prim.ListConstruct %39, %40 : (!torch.vtensor<[14],si64>, !torch.vtensor<[14],si64>) -> !torch.list<vtensor>
  %str = torch.constant.str "ij"
  %42 = torch.aten.meshgrid.indexing %41, %str : !torch.list<vtensor>, !torch.str -> !torch.list<vtensor>
  %43:2 = torch.prim.ListUnpack %42 : !torch.list<vtensor> -> !torch.vtensor<[14,14],si64>, !torch.vtensor<[14,14],si64>
  %44 = torch.prim.ListConstruct %43#0, %43#1 : (!torch.vtensor<[14,14],si64>, !torch.vtensor<[14,14],si64>) -> !torch.list<vtensor>
  %int0_55 = torch.constant.int 0
  %45 = torch.aten.stack %44, %int0_55 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[2,14,14],si64>
  %int2_56 = torch.constant.int 2
  %int196_57 = torch.constant.int 196
  %46 = torch.prim.ListConstruct %int2_56, %int196_57 : (!torch.int, !torch.int) -> !torch.list<int>
  %47 = torch.aten.view %45, %46 : !torch.vtensor<[2,14,14],si64>, !torch.list<int> -> !torch.vtensor<[2,196],si64>
  return %47 : !torch.vtensor<[2,196],si64>
}

// -----

// ViT lingbot patch coordinates.
// CHECK-LABEL: func.func @vit_lingbot_coordinates(
// CHECK: tensor.expand_shape {{.*}} : tensor<32xf32> into tensor<32x1xf32>
// CHECK: hip.expand({{.*}} : tensor<32x1xf32>, {{.*}}) outs({{.*}} : tensor<32x32xf32>)
// CHECK: tensor.expand_shape {{.*}} : tensor<32xf32> into tensor<1x32xf32>
// CHECK: hip.expand({{.*}} : tensor<1x32xf32>, {{.*}}) outs({{.*}} : tensor<32x32xf32>)
// CHECK: hip.concat({{.*}}) outs({{.*}} : tensor<32x32x2xf32>)
// CHECK-NOT: torch.
func.func @vit_lingbot_coordinates(%11: !torch.vtensor<[32],f32>, %14: !torch.vtensor<[32],f32>) -> !torch.vtensor<[32,32,2],f32> {
  %float3.200000e01 = torch.constant.float 3.200000e+01
  %12 = torch.aten.div.Scalar %11, %float3.200000e01 : !torch.vtensor<[32],f32>, !torch.float -> !torch.vtensor<[32],f32>
  %float3.200000e01_16 = torch.constant.float 3.200000e+01
  %15 = torch.aten.div.Scalar %14, %float3.200000e01_16 : !torch.vtensor<[32],f32>, !torch.float -> !torch.vtensor<[32],f32>
  %16 = torch.prim.ListConstruct %12, %15 : (!torch.vtensor<[32],f32>, !torch.vtensor<[32],f32>) -> !torch.list<vtensor>
  %str = torch.constant.str "ij"
  %17 = torch.aten.meshgrid.indexing %16, %str : !torch.list<vtensor>, !torch.str -> !torch.list<vtensor>
  %18:2 = torch.prim.ListUnpack %17 : !torch.list<vtensor> -> !torch.vtensor<[32,32],f32>, !torch.vtensor<[32,32],f32>
  %19 = torch.prim.ListConstruct %18#0, %18#1 : (!torch.vtensor<[32,32],f32>, !torch.vtensor<[32,32],f32>) -> !torch.list<vtensor>
  %int-1_17 = torch.constant.int -1
  %20 = torch.aten.stack %19, %int-1_17 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[32,32,2],f32>
  return %20 : !torch.vtensor<[32,32,2],f32>
}

// -----

// RT-DETR anchors: the second grid comes first in the stack.
// CHECK-LABEL: func.func @rtdetr_anchors(
// CHECK-SAME: %[[Y:[a-z0-9]+]]: tensor<80xf32>, %[[X:[a-z0-9]+]]: tensor<80xf32>)
// CHECK: %[[YL:.*]] = tensor.expand_shape %[[Y]] {{.*}} into tensor<80x1xf32>
// CHECK: %[[YG:.*]] = hip.expand({{.*}}) ins(%[[YL]],
// CHECK: %[[XL:.*]] = tensor.expand_shape %[[X]] {{.*}} into tensor<1x80xf32>
// CHECK: %[[XG:.*]] = hip.expand({{.*}}) ins(%[[XL]],
// CHECK: %[[XS:.*]] = tensor.expand_shape %[[XG]]
// CHECK: %[[YS:.*]] = tensor.expand_shape %[[YG]]
// CHECK: hip.concat({{.*}}) ins(%[[XS]], %[[YS]] :
// CHECK-NOT: torch.
func.func @rtdetr_anchors(%1216: !torch.vtensor<[80],f32>, %1218: !torch.vtensor<[80],f32>) -> !torch.vtensor<[80,80,2],f32> {
  %1219 = torch.prim.ListConstruct %1216, %1218 : (!torch.vtensor<[80],f32>, !torch.vtensor<[80],f32>) -> !torch.list<vtensor>
  %str_1333 = torch.constant.str "ij"
  %1220 = torch.aten.meshgrid.indexing %1219, %str_1333 : !torch.list<vtensor>, !torch.str -> !torch.list<vtensor>
  %1221:2 = torch.prim.ListUnpack %1220 : !torch.list<vtensor> -> !torch.vtensor<[80,80],f32>, !torch.vtensor<[80,80],f32>
  %1222 = torch.prim.ListConstruct %1221#1, %1221#0 : (!torch.vtensor<[80,80],f32>, !torch.vtensor<[80,80],f32>) -> !torch.list<vtensor>
  %int-1_1334 = torch.constant.int -1
  %1223 = torch.aten.stack %1222, %int-1_1334 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[80,80,2],f32>
  return %1223 : !torch.vtensor<[80,80,2],f32>
}

// -----

// RT-DETR position embedding, in FP64.
// CHECK-LABEL: func.func @rtdetr_positions_f64(
// CHECK: hip.expand({{.*}} : tensor<20x1xf64>, {{.*}}) outs({{.*}} : tensor<20x20xf64>)
// CHECK: hip.expand({{.*}} : tensor<1x20xf64>, {{.*}}) outs({{.*}} : tensor<20x20xf64>)
// CHECK-NOT: torch.
func.func @rtdetr_positions_f64(%645: !torch.vtensor<[20],f64>, %646: !torch.vtensor<[20],f64>) -> (!torch.vtensor<[400],f64>, !torch.vtensor<[400],f64>) {
  %647 = torch.prim.ListConstruct %645, %646 : (!torch.vtensor<[20],f64>, !torch.vtensor<[20],f64>) -> !torch.list<vtensor>
  %str = torch.constant.str "ij"
  %648 = torch.aten.meshgrid.indexing %647, %str : !torch.list<vtensor>, !torch.str -> !torch.list<vtensor>
  %649:2 = torch.prim.ListUnpack %648 : !torch.list<vtensor> -> !torch.vtensor<[20,20],f64>, !torch.vtensor<[20,20],f64>
  %int0_768 = torch.constant.int 0
  %650 = torch.aten.clone %649#0, %int0_768 : !torch.vtensor<[20,20],f64>, !torch.int -> !torch.vtensor<[20,20],f64>
  %int400_769 = torch.constant.int 400
  %651 = torch.prim.ListConstruct %int400_769 : (!torch.int) -> !torch.list<int>
  %652 = torch.aten._unsafe_view %650, %651 : !torch.vtensor<[20,20],f64>, !torch.list<int> -> !torch.vtensor<[400],f64>
  %int0_770 = torch.constant.int 0
  %654 = torch.aten.clone %649#1, %int0_770 : !torch.vtensor<[20,20],f64>, !torch.int -> !torch.vtensor<[20,20],f64>
  %int400_771 = torch.constant.int 400
  %655 = torch.prim.ListConstruct %int400_771 : (!torch.int) -> !torch.list<int>
  %656 = torch.aten._unsafe_view %654, %655 : !torch.vtensor<[20,20],f64>, !torch.list<int> -> !torch.vtensor<[400],f64>
  return %652, %656 : !torch.vtensor<[400],f64>, !torch.vtensor<[400],f64>
}

// -----

// The cases below are written by hand. "xy" swaps the first two axes only.
// CHECK-LABEL: func.func @xy_three_inputs(
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<3xf32>, %[[B:[a-z0-9]+]]: tensor<2xf32>, %[[C:[a-z0-9]+]]: tensor<4xf32>)
// CHECK: tensor.expand_shape %[[A]] {{.*}} into tensor<1x3x1xf32>
// CHECK: hip.expand({{.*}}) outs({{.*}} : tensor<2x3x4xf32>)
// CHECK: tensor.expand_shape %[[B]] {{.*}} into tensor<2x1x1xf32>
// CHECK: hip.expand({{.*}}) outs({{.*}} : tensor<2x3x4xf32>)
// CHECK: tensor.expand_shape %[[C]] {{.*}} into tensor<1x1x4xf32>
// CHECK: hip.expand({{.*}}) outs({{.*}} : tensor<2x3x4xf32>)
// CHECK-NOT: hip.transpose
// CHECK-NOT: torch.
func.func @xy_three_inputs(%a: !torch.vtensor<[3],f32>, %b: !torch.vtensor<[2],f32>, %c: !torch.vtensor<[4],f32>) -> (!torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,3,4],f32>) {
  %list = torch.prim.ListConstruct %a, %b, %c : (!torch.vtensor<[3],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[4],f32>) -> !torch.list<vtensor>
  %xy = torch.constant.str "xy"
  %grids = torch.aten.meshgrid.indexing %list, %xy : !torch.list<vtensor>, !torch.str -> !torch.list<vtensor>
  %g:3 = torch.prim.ListUnpack %grids : !torch.list<vtensor> -> !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,3,4],f32>
  return %g#0, %g#1, %g#2 : !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,3,4],f32>
}

// -----

// Without an indexing argument it is "ij". The second grid of a scalar and a
// vector repeats nothing.
// CHECK-LABEL: func.func @default_indexing_scalar(
// CHECK-SAME: %[[S:[a-z0-9]+]]: tensor<i64>, %[[V:[a-z0-9]+]]: tensor<4xi64>)
// CHECK: %[[SL:.*]] = tensor.expand_shape %[[S]] {{.*}} : tensor<i64> into tensor<1x1xi64>
// CHECK: %[[SG:.*]] = hip.expand({{.*}}) ins(%[[SL]],
// CHECK: %[[VG:.*]] = tensor.expand_shape %[[V]] {{.*}} : tensor<4xi64> into tensor<1x4xi64>
// CHECK-NOT: hip.expand
// CHECK: return %[[SG]], %[[VG]]
func.func @default_indexing_scalar(%s: !torch.vtensor<[],si64>, %v: !torch.vtensor<[4],si64>) -> (!torch.vtensor<[1,4],si64>, !torch.vtensor<[1,4],si64>) {
  %list = torch.prim.ListConstruct %s, %v : (!torch.vtensor<[],si64>, !torch.vtensor<[4],si64>) -> !torch.list<vtensor>
  %grids = torch.aten.meshgrid %list : !torch.list<vtensor> -> !torch.list<vtensor>
  %g:2 = torch.prim.ListUnpack %grids : !torch.list<vtensor> -> !torch.vtensor<[1,4],si64>, !torch.vtensor<[1,4],si64>
  return %g#0, %g#1 : !torch.vtensor<[1,4],si64>, !torch.vtensor<[1,4],si64>
}

// -----

// One input is its own grid, also with "xy".
// CHECK-LABEL: func.func @one_input(
// CHECK-SAME: %[[V:[a-z0-9]+]]: tensor<4xf32>)
// CHECK-NEXT: return %[[V]]
func.func @one_input(%v: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %list = torch.prim.ListConstruct %v : (!torch.vtensor<[4],f32>) -> !torch.list<vtensor>
  %xy = torch.constant.str "xy"
  %grids = torch.aten.meshgrid.indexing %list, %xy : !torch.list<vtensor>, !torch.str -> !torch.list<vtensor>
  %g = torch.prim.ListUnpack %grids : !torch.list<vtensor> -> !torch.vtensor<[4],f32>
  return %g : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @dynamic_sizes(
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<?xf32>, %[[B:[a-z0-9]+]]: tensor<?xf32>)
// CHECK: %[[N:.*]] = tensor.dim %[[A]]
// CHECK: %[[M:.*]] = tensor.dim %[[B]]
// CHECK: tensor.expand_shape %[[A]] {{.*}} : tensor<?xf32> into tensor<?x1xf32>
// CHECK: tensor.empty(%[[N]], %[[M]]) : tensor<?x?xf32>
// CHECK: hip.expand
// CHECK: tensor.expand_shape %[[B]] {{.*}} : tensor<?xf32> into tensor<1x?xf32>
// CHECK: tensor.empty(%[[N]], %[[M]]) : tensor<?x?xf32>
// CHECK: hip.expand
// CHECK-NOT: torch.
func.func @dynamic_sizes(%a: !torch.vtensor<[?],f32>, %b: !torch.vtensor<[?],f32>) -> (!torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],f32>) {
  %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[?],f32>, !torch.vtensor<[?],f32>) -> !torch.list<vtensor>
  %ij = torch.constant.str "ij"
  %grids = torch.aten.meshgrid.indexing %list, %ij : !torch.list<vtensor>, !torch.str -> !torch.list<vtensor>
  %g:2 = torch.prim.ListUnpack %grids : !torch.list<vtensor> -> !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],f32>
  return %g#0, %g#1 : !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],f32>
}
