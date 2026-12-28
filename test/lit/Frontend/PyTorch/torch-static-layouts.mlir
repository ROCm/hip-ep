// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Slice, cat, select, pad, unsqueeze, squeeze, broadcast and slice_scatter on
// static shapes become views plus hip.concat, hip.pad and hip.expand.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x4xf32>) -> tensor<2x4xf32>
// CHECK: [[PREFIX:%.*]] = tensor.extract_slice [[IN]][0, 0] [2, 2] [1, 1] : tensor<2x4xf32> to tensor<2x2xf32>
// CHECK-NEXT: [[SUFFIX:%.*]] = tensor.extract_slice [[IN]][0, 2] [2, 2] [1, 1] : tensor<2x4xf32> to tensor<2x2xf32>
// CHECK-NEXT: [[EMPTY:%.*]] = tensor.empty() : tensor<2x4xf32>
// CHECK-NEXT: [[CAT:%.*]] = hip.concat([[CTX]]) ins([[SUFFIX]], [[PREFIX]] : tensor<2x2xf32>, tensor<2x2xf32>) outs([[EMPTY]] : tensor<2x4xf32>) {axis = 1 : i64} : tensor<2x4xf32>
// CHECK-NEXT: [[ROW:%.*]] = tensor.extract_slice [[CAT]][0, 0] [1, 4] [1, 1] : tensor<2x4xf32> to tensor<1x4xf32>
// CHECK-NEXT: [[SEL:%.*]] = tensor.collapse_shape [[ROW]] {{\[\[}}0, 1{{\]\]}} : tensor<1x4xf32> into tensor<4xf32>
// CHECK: [[PADEMPTY:%.*]] = tensor.empty() : tensor<7xf32>
// CHECK-NEXT: [[PADIDX:%.*]] = hip.constant {value = dense<[1, 2]> : tensor<2xi64>} : tensor<2xi64>
// CHECK-NEXT: [[PAD:%.*]] = hip.pad([[CTX]]) ins([[SEL]], [[PADIDX]] : tensor<4xf32>, tensor<2xi64>) outs([[PADEMPTY]] : tensor<7xf32>) {static_constant_value = -2.000000e+00 : f32, static_lower_pads = array<i64: 1>} : tensor<7xf32>
// CHECK-NEXT: [[UNSQ:%.*]] = tensor.expand_shape [[PAD]] {{\[\[}}0, 1{{\]\]}} output_shape [1, 7] : tensor<7xf32> into tensor<1x7xf32>
// CHECK-NEXT: [[SQ:%.*]] = tensor.collapse_shape [[UNSQ]] {{\[\[}}0, 1{{\]\]}} : tensor<1x7xf32> into tensor<7xf32>
// CHECK: [[BCEMPTY:%.*]] = tensor.empty() : tensor<2x7xf32>
// CHECK-NEXT: [[BCSHAPE:%.*]] = hip.constant {value = dense<[2, 7]> : tensor<2xi64>} : tensor<2xi64>
// CHECK-NEXT: [[BC:%.*]] = hip.expand([[CTX]]) ins([[SQ]], [[BCSHAPE]] : tensor<7xf32>, tensor<2xi64>) outs([[BCEMPTY]] : tensor<2x7xf32>) : tensor<2x7xf32>
// CHECK: [[PATCH:%.*]] = tensor.extract_slice [[BC]][0, 1] [2, 2] [1, 1] : tensor<2x7xf32> to tensor<2x2xf32>
// CHECK-NEXT: [[OUT:%.*]] = tensor.insert_slice [[PATCH]] into [[CAT]][0, 2] [2, 2] [1, 1] : tensor<2x2xf32> into tensor<2x4xf32>
// CHECK-NEXT: return [[OUT]] : tensor<2x4xf32>
// CHECK-NOT: torch.

// Static slices with an omitted end, including Torch-MLIR's partial shape.
module {
  func.func @main(%input: !torch.vtensor<[2,4],f32>) -> !torch.vtensor<[2,4],f32> {
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %minus_two = torch.constant.int -2
    %none = torch.constant.none
    %fill = torch.constant.float -2.000000e+00
    %prefix = torch.aten.slice.Tensor %input, %one, %zero, %two, %one : !torch.vtensor<[2,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,2],f32>
    %suffix = torch.aten.slice.Tensor %input, %one, %minus_two, %none, %one : !torch.vtensor<[2,4],f32>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[2,?],f32>
    %parts = torch.prim.ListConstruct %suffix, %prefix : (!torch.vtensor<[2,?],f32>, !torch.vtensor<[2,2],f32>) -> !torch.list<vtensor<[2,?],f32>>
    %cat = torch.aten.cat %parts, %one : !torch.list<vtensor<[2,?],f32>>, !torch.int -> !torch.vtensor<[2,4],f32>
    %row = torch.aten.select.int %cat, %zero, %zero : !torch.vtensor<[2,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[4],f32>
    %paddings = torch.prim.ListConstruct %one, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %pad = torch.aten.constant_pad_nd %row, %paddings, %fill : !torch.vtensor<[4],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[7],f32>
    %leading = torch.aten.unsqueeze %pad, %zero : !torch.vtensor<[7],f32>, !torch.int -> !torch.vtensor<[1,7],f32>
    %squeezed = torch.aten.squeeze.dim %leading, %zero : !torch.vtensor<[1,7],f32>, !torch.int -> !torch.vtensor<[7],f32>
    %seven = torch.constant.int 7
    %dims = torch.prim.ListConstruct %two, %seven : (!torch.int, !torch.int) -> !torch.list<int>
    %broadcast = torch.aten.broadcast_to %squeezed, %dims : !torch.vtensor<[7],f32>, !torch.list<int> -> !torch.vtensor<[2,7],f32>
    %three = torch.constant.int 3
    %suffix_patch = torch.aten.slice.Tensor %broadcast, %one, %one, %three, %one : !torch.vtensor<[2,7],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,2],f32>
    %updated = torch.aten.slice_scatter %cat, %suffix_patch, %one, %minus_two, %none, %one : !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,2],f32>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[2,4],f32>
    return %updated : !torch.vtensor<[2,4],f32>
  }
}
