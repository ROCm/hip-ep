// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// hip.matmul takes its batch count from the left operand and repeats only a
// right one, so the left operand of every product must hold all batches.

// Mamba, one text: the unit batch folds away.
// CHECK-LABEL: func.func @mamba_one_text(
// CHECK-SAME: %[[W:[a-z0-9]+]]: tensor<1536x48xf32>)
// CHECK: %[[X:.*]] = hip.transpose
// CHECK: %[[X2:.*]] = tensor.collapse_shape %[[X]] {{\[\[}}0, 1], [2]] : tensor<1x48x128xf32> into tensor<48x128xf32>
// CHECK: %[[P:.*]] = hip.matmul({{.*}}) ins(%[[W]], %[[X2]] : tensor<1536x48xf32>, tensor<48x128xf32>)
// CHECK: tensor.expand_shape %[[P]] {{.*}} into tensor<1x1536x128xf32>
// CHECK-NOT: hip.expand
// CHECK-NOT: torch.
func.func @mamba_one_text(%34: !torch.vtensor<[1,128,48],f32>, %36: !torch.vtensor<[1536,48],f32>) -> !torch.vtensor<[1,1536,128],f32> {
  %int1_51 = torch.constant.int 1
  %int2_52 = torch.constant.int 2
  %35 = torch.aten.transpose.int %34, %int1_51, %int2_52 : !torch.vtensor<[1,128,48],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,48,128],f32>
  %37 = torch.aten.matmul %36, %35 : !torch.vtensor<[1536,48],f32>, !torch.vtensor<[1,48,128],f32> -> !torch.vtensor<[1,1536,128],f32>
  return %37 : !torch.vtensor<[1,1536,128],f32>
}

// -----

// Mamba, two texts: the weight is expanded, which writes less than transposes.
// CHECK-LABEL: func.func @mamba_two_texts(
// CHECK-SAME: %[[W:[a-z0-9]+]]: tensor<1536x48xf32>)
// CHECK: %[[X:.*]] = hip.transpose
// CHECK: %[[W2:.*]] = hip.expand({{.*}}) ins(%[[W]], {{.*}}) outs({{.*}} : tensor<2x1536x48xf32>)
// CHECK: %[[P:.*]] = hip.matmul({{.*}}) ins(%[[W2]], %[[X]] : tensor<2x1536x48xf32>, tensor<2x48x64xf32>)
// CHECK-NEXT: return %[[P]]
func.func @mamba_two_texts(%34: !torch.vtensor<[2,64,48],f32>, %36: !torch.vtensor<[1536,48],f32>) -> !torch.vtensor<[2,1536,64],f32> {
  %int1_51 = torch.constant.int 1
  %int2_52 = torch.constant.int 2
  %35 = torch.aten.transpose.int %34, %int1_51, %int2_52 : !torch.vtensor<[2,64,48],f32>, !torch.int, !torch.int -> !torch.vtensor<[2,48,64],f32>
  %37 = torch.aten.matmul %36, %35 : !torch.vtensor<[1536,48],f32>, !torch.vtensor<[2,48,64],f32> -> !torch.vtensor<[2,1536,64],f32>
  return %37 : !torch.vtensor<[2,1536,64],f32>
}

// -----

// Mamba, any number of texts.
// CHECK-LABEL: func.func @mamba_any_texts(
// CHECK-SAME: %[[W:[a-z0-9]+]]: tensor<1536x48xf32>)
// CHECK: %[[X:.*]] = hip.transpose
// CHECK: tensor.dim %[[X]], %c0
// CHECK: %[[E:.*]] = tensor.empty(%{{.*}}) : tensor<?x1536x48xf32>
// CHECK: %[[W2:.*]] = hip.expand({{.*}}) ins(%[[W]], {{.*}}) outs(%[[E]] : tensor<?x1536x48xf32>)
// CHECK: hip.matmul({{.*}}) ins(%[[W2]], %[[X]] : tensor<?x1536x48xf32>, tensor<?x48x64xf32>) outs({{.*}} : tensor<?x1536x64xf32>)
// CHECK-NOT: torch.
func.func @mamba_any_texts(%36: !torch.vtensor<[?,64,48],f32>, %38: !torch.vtensor<[1536,48],f32>) -> !torch.vtensor<[?,1536,64],f32> {
  %0 = torch.symbolic_int "s53" {min_val = 2, max_val = 64} : !torch.int
  torch.bind_symbolic_shape %36, [%0], affine_map<()[s0] -> (s0, 64, 48)> : !torch.vtensor<[?,64,48],f32>
  %int1_52 = torch.constant.int 1
  %int2_53 = torch.constant.int 2
  %37 = torch.aten.transpose.int %36, %int1_52, %int2_53 : !torch.vtensor<[?,64,48],f32>, !torch.int, !torch.int -> !torch.vtensor<[?,48,64],f32>
  torch.bind_symbolic_shape %37, [%0], affine_map<()[s0] -> (s0, 48, 64)> : !torch.vtensor<[?,48,64],f32>
  %39 = torch.aten.matmul %38, %37 : !torch.vtensor<[1536,48],f32>, !torch.vtensor<[?,48,64],f32> -> !torch.vtensor<[?,1536,64],f32>
  torch.bind_symbolic_shape %39, [%0], affine_map<()[s0] -> (s0, 1536, 64)> : !torch.vtensor<[?,1536,64],f32>
  return %39 : !torch.vtensor<[?,1536,64],f32>
}

// -----

// Mamba, five texts of six tokens: X^T @ W^T writes less than five weights.
// CHECK-LABEL: func.func @mamba_short_texts(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<5x48x6xf32>, %[[W:[a-z0-9]+]]: tensor<1536x48xf32>)
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[X]] : tensor<5x48x6xf32>) outs({{.*}} : tensor<5x6x48xf32>) {perm = [0, 2, 1]}
// CHECK: %[[R:.*]] = tensor.collapse_shape %[[T]] {{\[\[}}0, 1], [2]] : tensor<5x6x48xf32> into tensor<30x48xf32>
// CHECK: %[[P:.*]] = hip.matmul({{.*}}) ins(%[[R]], %[[W]] : tensor<30x48xf32>, tensor<1536x48xf32>) outs({{.*}} : tensor<30x1536xf32>) {transB = 1 : i64}
// CHECK: %[[Q:.*]] = tensor.expand_shape %[[P]] {{.*}} into tensor<5x6x1536xf32>
// CHECK: hip.transpose({{.*}}) ins(%[[Q]] : tensor<5x6x1536xf32>) outs({{.*}} : tensor<5x1536x6xf32>) {perm = [0, 2, 1]}
// CHECK-NOT: hip.expand
// CHECK-NOT: torch.
func.func @mamba_short_texts(%35: !torch.vtensor<[5,48,6],f32>, %36: !torch.vtensor<[1536,48],f32>) -> !torch.vtensor<[5,1536,6],f32> {
  %37 = torch.aten.matmul %36, %35 : !torch.vtensor<[1536,48],f32>, !torch.vtensor<[5,48,6],f32> -> !torch.vtensor<[5,1536,6],f32>
  return %37 : !torch.vtensor<[5,1536,6],f32>
}

// -----

// Mamba, three texts of one token: with one column the transposes are views.
// CHECK-LABEL: func.func @mamba_one_token(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<3x48x1xf32>, %[[W:[a-z0-9]+]]: tensor<1536x48xf32>)
// CHECK: %[[R:.*]] = tensor.collapse_shape %[[X]] {{\[\[}}0], [1, 2]] : tensor<3x48x1xf32> into tensor<3x48xf32>
// CHECK: %[[P:.*]] = hip.matmul({{.*}}) ins(%[[R]], %[[W]] : tensor<3x48xf32>, tensor<1536x48xf32>) outs({{.*}} : tensor<3x1536xf32>) {transB = 1 : i64}
// CHECK: tensor.expand_shape %[[P]] {{\[\[}}0], [1, 2]] {{.*}} into tensor<3x1536x1xf32>
// CHECK-NOT: hip.
// CHECK-NOT: torch.
func.func @mamba_one_token(%35: !torch.vtensor<[3,48,1],f32>, %36: !torch.vtensor<[1536,48],f32>) -> !torch.vtensor<[3,1536,1],f32> {
  %37 = torch.aten.matmul %36, %35 : !torch.vtensor<[1536,48],f32>, !torch.vtensor<[3,48,1],f32> -> !torch.vtensor<[3,1536,1],f32>
  return %37 : !torch.vtensor<[3,1536,1],f32>
}

// -----

// Wav2Vec2-Conformer relative positions: one right matrix per head serves all
// clips, and the clips are not next to the matrix, so it is expanded.
// CHECK-LABEL: func.func @conformer_positions(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<2x12x12x64xf32>, %[[P:[a-z0-9]+]]: tensor<1x12x64x23xf32>)
// CHECK: %[[Q2:.*]] = tensor.collapse_shape %[[Q]] {{\[\[}}0, 1], [2], [3]] : tensor<2x12x12x64xf32> into tensor<24x12x64xf32>
// CHECK: %[[E:.*]] = hip.expand({{.*}}) ins(%[[P]], {{.*}}) outs({{.*}} : tensor<2x12x64x23xf32>)
// CHECK: %[[P2:.*]] = tensor.collapse_shape %[[E]] {{\[\[}}0, 1], [2], [3]] : tensor<2x12x64x23xf32> into tensor<24x64x23xf32>
// CHECK: hip.matmul({{.*}}) ins(%[[Q2]], %[[P2]] :
// CHECK: tensor.expand_shape {{.*}} into tensor<2x12x12x23xf32>
// CHECK-NOT: torch.
func.func @conformer_positions(%29: !torch.vtensor<[2,12,12,64],f32>, %25: !torch.vtensor<[1,12,64,23],f32>) -> !torch.vtensor<[2,12,12,23],f32> {
  %30 = torch.aten.matmul %29, %25 : !torch.vtensor<[2,12,12,64],f32>, !torch.vtensor<[1,12,64,23],f32> -> !torch.vtensor<[2,12,12,23],f32>
  return %30 : !torch.vtensor<[2,12,12,23],f32>
}

// -----

// Wav2Vec2-Conformer content scores for any number of clips.
// CHECK-LABEL: func.func @conformer_any_clips(
// CHECK: tensor.collapse_shape {{.*}} : tensor<?x12x12x64xf32> into tensor<?x12x64xf32>
// CHECK: tensor.collapse_shape {{.*}} : tensor<?x12x64x12xf32> into tensor<?x64x12xf32>
// CHECK: hip.matmul({{.*}} : tensor<?x12x64xf32>, tensor<?x64x12xf32>)
// CHECK: tensor.expand_shape {{.*}} into tensor<?x12x12x12xf32>
// CHECK-NOT: hip.expand
// CHECK-NOT: torch.
func.func @conformer_any_clips(%45: !torch.vtensor<[?,12,12,64],f32>, %15: !torch.vtensor<[?,12,12,64],f32>) -> !torch.vtensor<[?,12,12,12],f32> {
  %0 = torch.symbolic_int "s53" {min_val = 2, max_val = 64} : !torch.int
  torch.bind_symbolic_shape %45, [%0], affine_map<()[s0] -> (s0, 12, 12, 64)> : !torch.vtensor<[?,12,12,64],f32>
  torch.bind_symbolic_shape %15, [%0], affine_map<()[s0] -> (s0, 12, 12, 64)> : !torch.vtensor<[?,12,12,64],f32>
  %int2_39 = torch.constant.int 2
  %int3_40 = torch.constant.int 3
  %46 = torch.aten.transpose.int %15, %int2_39, %int3_40 : !torch.vtensor<[?,12,12,64],f32>, !torch.int, !torch.int -> !torch.vtensor<[?,12,64,12],f32>
  torch.bind_symbolic_shape %46, [%0], affine_map<()[s0] -> (s0, 12, 64, 12)> : !torch.vtensor<[?,12,64,12],f32>
  %47 = torch.aten.matmul %45, %46 : !torch.vtensor<[?,12,12,64],f32>, !torch.vtensor<[?,12,64,12],f32> -> !torch.vtensor<[?,12,12,12],f32>
  torch.bind_symbolic_shape %47, [%0], affine_map<()[s0] -> (s0, 12, 12, 12)> : !torch.vtensor<[?,12,12,12],f32>
  return %47 : !torch.vtensor<[?,12,12,12],f32>
}

// -----

// VITS relative positions: heads and clips become rows.
// CHECK-LABEL: func.func @vits_positions(
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<4x8x96xf32>, %[[P:[a-z0-9]+]]: tensor<1x96x15xf32>)
// CHECK: %[[Q2:.*]] = tensor.collapse_shape %[[Q]] {{.*}} into tensor<32x96xf32>
// CHECK: %[[P2:.*]] = tensor.collapse_shape %[[P]] {{.*}} into tensor<96x15xf32>
// CHECK: hip.matmul({{.*}}) ins(%[[Q2]], %[[P2]] :
// CHECK: tensor.expand_shape {{.*}} into tensor<4x8x15xf32>
// CHECK-NOT: hip.expand
func.func @vits_positions(%23: !torch.vtensor<[4,8,96],f32>, %34: !torch.vtensor<[1,96,15],f32>) -> !torch.vtensor<[4,8,15],f32> {
  %35 = torch.aten.matmul %23, %34 : !torch.vtensor<[4,8,96],f32>, !torch.vtensor<[1,96,15],f32> -> !torch.vtensor<[4,8,15],f32>
  return %35 : !torch.vtensor<[4,8,15],f32>
}

// -----

// SAM point embedding: a rank-4 operand times one matrix.
// CHECK-LABEL: func.func @sam_points(
// CHECK: tensor.collapse_shape {{.*}} : tensor<2x3x2x2xf32> into tensor<12x2xf32>
// CHECK: hip.matmul({{.*}} : tensor<12x2xf32>, tensor<2x128xf32>)
// CHECK: tensor.expand_shape {{.*}} into tensor<2x3x2x128xf32>
// CHECK-NOT: hip.expand
func.func @sam_points(%2: !torch.vtensor<[2,3,2,2],f32>, %3: !torch.vtensor<[2,128],f32>) -> !torch.vtensor<[2,3,2,128],f32> {
  %4 = torch.aten.matmul %2, %3 : !torch.vtensor<[2,3,2,2],f32>, !torch.vtensor<[2,128],f32> -> !torch.vtensor<[2,3,2,128],f32>
  return %4 : !torch.vtensor<[2,3,2,128],f32>
}

// -----

// MPNet attention scores: equal batches join.
// CHECK-LABEL: func.func @mpnet_attention(
// CHECK: hip.transpose
// CHECK: tensor.collapse_shape {{.*}} into tensor<24x16x64xf32>
// CHECK: tensor.collapse_shape {{.*}} into tensor<24x64x16xf32>
// CHECK: hip.matmul({{.*}} : tensor<24x16x64xf32>, tensor<24x64x16xf32>)
// CHECK: tensor.expand_shape {{.*}} into tensor<2x12x16x16xf32>
// CHECK-NOT: hip.expand
func.func @mpnet_attention(%64: !torch.vtensor<[2,12,16,64],f32>, %70: !torch.vtensor<[2,12,16,64],f32>) -> !torch.vtensor<[2,12,16,16],f32> {
  %int-1_134 = torch.constant.int -1
  %int-2 = torch.constant.int -2
  %77 = torch.aten.transpose.int %70, %int-1_134, %int-2 : !torch.vtensor<[2,12,16,64],f32>, !torch.int, !torch.int -> !torch.vtensor<[2,12,64,16],f32>
  %78 = torch.aten.matmul %64, %77 : !torch.vtensor<[2,12,16,64],f32>, !torch.vtensor<[2,12,64,16],f32> -> !torch.vtensor<[2,12,16,16],f32>
  return %78 : !torch.vtensor<[2,12,16,16],f32>
}

// -----

// The cases below are written by hand: no model with them was found.

// One right matrix per group: only the axes next to the matrix fold.
// CHECK-LABEL: func.func @groups_right(
// CHECK: tensor.collapse_shape {{.*}} : tensor<2x6x3x4xf32> into tensor<2x18x4xf32>
// CHECK: tensor.collapse_shape {{.*}} : tensor<2x1x4x5xf32> into tensor<2x4x5xf32>
// CHECK: hip.matmul({{.*}} : tensor<2x18x4xf32>, tensor<2x4x5xf32>)
// CHECK: tensor.expand_shape {{.*}} into tensor<2x6x3x5xf32>
// CHECK-NOT: hip.expand
func.func @groups_right(%a: !torch.vtensor<[2,6,3,4],f32>, %b: !torch.vtensor<[2,1,4,5],f32>) -> !torch.vtensor<[2,6,3,5],f32> {
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[2,6,3,4],f32>, !torch.vtensor<[2,1,4,5],f32> -> !torch.vtensor<[2,6,3,5],f32>
  return %0 : !torch.vtensor<[2,6,3,5],f32>
}

// -----

// One left matrix per group and one column.
// CHECK-LABEL: func.func @groups_left(
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<2x1x16x16xf32>, %[[B:[a-z0-9]+]]: tensor<2x6x16x1xf32>)
// CHECK: %[[A2:.*]] = tensor.collapse_shape %[[A]] {{.*}} into tensor<2x16x16xf32>
// CHECK: %[[B2:.*]] = tensor.collapse_shape %[[B]] {{.*}} into tensor<2x6x16xf32>
// CHECK: hip.matmul({{.*}}) ins(%[[B2]], %[[A2]] : {{.*}}) outs({{.*}} : tensor<2x6x16xf32>) {transB = 1 : i64}
// CHECK: tensor.expand_shape {{.*}} into tensor<2x6x16x1xf32>
// CHECK-NOT: hip.
func.func @groups_left(%a: !torch.vtensor<[2,1,16,16],f32>, %b: !torch.vtensor<[2,6,16,1],f32>) -> !torch.vtensor<[2,6,16,1],f32> {
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[2,1,16,16],f32>, !torch.vtensor<[2,6,16,1],f32> -> !torch.vtensor<[2,6,16,1],f32>
  return %0 : !torch.vtensor<[2,6,16,1],f32>
}

// -----

// Each operand lacks a batch axis: both are expanded.
// CHECK-LABEL: func.func @both_expand(
// CHECK: hip.expand({{.*}}) outs({{.*}} : tensor<2x5x3x4xf16>)
// CHECK: hip.expand({{.*}}) outs({{.*}} : tensor<2x5x4x6xf16>)
// CHECK: hip.matmul({{.*}} : tensor<10x3x4xf16>, tensor<10x4x6xf16>)
// CHECK: tensor.expand_shape {{.*}} into tensor<2x5x3x6xf16>
func.func @both_expand(%a: !torch.vtensor<[2,1,3,4],f16>, %b: !torch.vtensor<[5,4,6],f16>) -> !torch.vtensor<[2,5,3,6],f16> {
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[2,1,3,4],f16>, !torch.vtensor<[5,4,6],f16> -> !torch.vtensor<[2,5,3,6],f16>
  return %0 : !torch.vtensor<[2,5,3,6],f16>
}

// -----

// Batch axes that expand alike join, so eight of them fit in hip.expand.
// CHECK-LABEL: func.func @many_axes(
// CHECK: hip.expand({{.*}}) outs({{.*}} : tensor<16x16x3x4xf32>)
// CHECK: hip.expand({{.*}}) outs({{.*}} : tensor<16x16x4x5xf32>)
// CHECK: hip.matmul({{.*}} : tensor<256x3x4xf32>, tensor<256x4x5xf32>)
func.func @many_axes(%a: !torch.vtensor<[2,2,2,2,1,1,1,1,3,4],f32>, %b: !torch.vtensor<[2,2,2,2,4,5],f32>) -> !torch.vtensor<[2,2,2,2,2,2,2,2,3,5],f32> {
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[2,2,2,2,1,1,1,1,3,4],f32>, !torch.vtensor<[2,2,2,2,4,5],f32> -> !torch.vtensor<[2,2,2,2,2,2,2,2,3,5],f32>
  return %0 : !torch.vtensor<[2,2,2,2,2,2,2,2,3,5],f32>
}

// -----

// A vector loses its unit axis again, also next to batches.
// CHECK-LABEL: func.func @batch_times_vector(
// CHECK: hip.matmul({{.*}} : tensor<6x4xf32>, tensor<4x1xf32>)
// CHECK: tensor.collapse_shape {{.*}} into tensor<2x3xf32>
// CHECK-LABEL: func.func @vector_times_batch(
// CHECK: hip.expand({{.*}}) outs({{.*}} : tensor<2x1x4xf32>)
// CHECK: hip.matmul({{.*}} : tensor<2x1x4xf32>, tensor<2x4x5xf32>)
// CHECK: tensor.collapse_shape {{.*}} into tensor<2x5xf32>
func.func @batch_times_vector(%a: !torch.vtensor<[2,3,4],f32>, %b: !torch.vtensor<[4],f32>) -> !torch.vtensor<[2,3],f32> {
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],f32>
}
func.func @vector_times_batch(%a: !torch.vtensor<[4],f32>, %b: !torch.vtensor<[2,4,5],f32>) -> !torch.vtensor<[2,5],f32> {
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[4],f32>, !torch.vtensor<[2,4,5],f32> -> !torch.vtensor<[2,5],f32>
  return %0 : !torch.vtensor<[2,5],f32>
}
