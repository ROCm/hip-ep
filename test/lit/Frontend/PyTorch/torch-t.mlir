// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// MobileBERT output head: the word embedding is transposed for the decoder.
// CHECK-LABEL: func.func @mobilebert_decoder(
// CHECK-SAME: %[[W:[a-z0-9]+]]: tensor<30522x128xf32>, %[[D:[a-z0-9]+]]: tensor<384x30522xf32>)
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[W]] : tensor<30522x128xf32>) outs({{.*}} : tensor<128x30522xf32>) {perm = [1, 0]}
// CHECK: hip.concat({{.*}}) ins(%[[T]], %[[D]] :
// CHECK-NOT: hip.transpose
// CHECK-NOT: torch.
func.func @mobilebert_decoder(%147: !torch.vtensor<[1,16,512],f32>, %148: !torch.vtensor<[30522,128],f32>, %150: !torch.vtensor<[384,30522],f32>) -> !torch.vtensor<[1,16,30522],f32> {
  %149 = torch.aten.t %148 : !torch.vtensor<[30522,128],f32> -> !torch.vtensor<[128,30522],f32>
  %151 = torch.aten.alias %150 : !torch.vtensor<[384,30522],f32> -> !torch.vtensor<[384,30522],f32>
  %152 = torch.prim.ListConstruct %149, %151 : (!torch.vtensor<[128,30522],f32>, !torch.vtensor<[384,30522],f32>) -> !torch.list<vtensor>
  %int0_97 = torch.constant.int 0
  %153 = torch.aten.cat %152, %int0_97 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[512,30522],f32>
  %154 = torch.aten.matmul %147, %153 : !torch.vtensor<[1,16,512],f32>, !torch.vtensor<[512,30522],f32> -> !torch.vtensor<[1,16,30522],f32>
  return %154 : !torch.vtensor<[1,16,30522],f32>
}

// -----

// CLIP logits for any number of texts and images.
// CHECK-LABEL: func.func @clip_logits(
// CHECK-SAME: %[[TEXT:[a-z0-9]+]]: tensor<?x512xf32>, %[[IMAGE:[a-z0-9]+]]: tensor<?x512xf32>, %{{.*}}: tensor<f32>)
// CHECK: %[[N:.*]] = tensor.dim %[[IMAGE]], %c0
// CHECK: %[[E:.*]] = tensor.empty(%[[N]]) : tensor<512x?xf32>
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[IMAGE]] : tensor<?x512xf32>) outs(%[[E]] : tensor<512x?xf32>) {perm = [1, 0]}
// CHECK: hip.matmul({{.*}}) ins(%[[TEXT]], %[[T]] :
// CHECK: %[[L:.*]] = hip.mul
// CHECK: %[[R:.*]] = hip.transpose({{.*}}) ins(%[[L]] : tensor<?x?xf32>) outs({{.*}} : tensor<?x?xf32>) {perm = [1, 0]}
// CHECK: return %[[R]]
func.func @clip_logits(%168: !torch.vtensor<[?,512],f32>, %163: !torch.vtensor<[?,512],f32>, %172: !torch.vtensor<[],f32>) -> !torch.vtensor<[?,?],f32> {
  %0 = torch.symbolic_int "s53" {min_val = 2, max_val = 64} : !torch.int
  %1 = torch.symbolic_int "s23" {min_val = 2, max_val = 64} : !torch.int
  torch.bind_symbolic_shape %168, [%0], affine_map<()[s0] -> (s0, 512)> : !torch.vtensor<[?,512],f32>
  torch.bind_symbolic_shape %163, [%1], affine_map<()[s0] -> (s0, 512)> : !torch.vtensor<[?,512],f32>
  %169 = torch.aten.t %163 : !torch.vtensor<[?,512],f32> -> !torch.vtensor<[512,?],f32>
  torch.bind_symbolic_shape %169, [%1], affine_map<()[s0] -> (512, s0)> : !torch.vtensor<[512,?],f32>
  %170 = torch.aten.matmul %168, %169 : !torch.vtensor<[?,512],f32>, !torch.vtensor<[512,?],f32> -> !torch.vtensor<[?,?],f32>
  torch.bind_symbolic_shape %170, [%1, %0], affine_map<()[s0, s1] -> (s1, s0)> : !torch.vtensor<[?,?],f32>
  %173 = torch.aten.mul.Tensor %170, %172 : !torch.vtensor<[?,?],f32>, !torch.vtensor<[],f32> -> !torch.vtensor<[?,?],f32>
  torch.bind_symbolic_shape %173, [%1, %0], affine_map<()[s0, s1] -> (s1, s0)> : !torch.vtensor<[?,?],f32>
  %174 = torch.aten.t %173 : !torch.vtensor<[?,?],f32> -> !torch.vtensor<[?,?],f32>
  torch.bind_symbolic_shape %174, [%1, %0], affine_map<()[s0, s1] -> (s0, s1)> : !torch.vtensor<[?,?],f32>
  return %174 : !torch.vtensor<[?,?],f32>
}

// -----

// DAC codebook distances: a matrix and a column.
// CHECK-LABEL: func.func @dac_codebook(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<20x8xf32>, %[[BOOK:[a-z0-9]+]]: tensor<1024x8xf32>, %[[NORM:[a-z0-9]+]]: tensor<1024x1xf32>)
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[BOOK]] : tensor<1024x8xf32>) outs({{.*}} : tensor<8x1024xf32>) {perm = [1, 0]}
// CHECK: hip.matmul({{.*}}) ins(%[[X]], %[[T]] :
// CHECK: %[[C:.*]] = hip.transpose({{.*}}) ins(%[[NORM]] : tensor<1024x1xf32>) outs({{.*}} : tensor<1x1024xf32>) {perm = [1, 0]}
// CHECK: hip.add({{.*}}) ins({{.*}}, %[[C]] :
// CHECK-NOT: torch.
func.func @dac_codebook(%21: !torch.vtensor<[20,8],f32>, %17: !torch.vtensor<[1024,8],f32>, %28: !torch.vtensor<[1024,1],f32>) -> !torch.vtensor<[20,1024],f32> {
  %22 = torch.aten.t %17 : !torch.vtensor<[1024,8],f32> -> !torch.vtensor<[8,1024],f32>
  %23 = torch.aten.matmul %21, %22 : !torch.vtensor<[20,8],f32>, !torch.vtensor<[8,1024],f32> -> !torch.vtensor<[20,1024],f32>
  %25 = torch.aten.neg %23 : !torch.vtensor<[20,1024],f32> -> !torch.vtensor<[20,1024],f32>
  %29 = torch.aten.t %28 : !torch.vtensor<[1024,1],f32> -> !torch.vtensor<[1,1024],f32>
  %int1_20 = torch.constant.int 1
  %30 = torch.aten.add.Tensor %25, %29, %int1_20 : !torch.vtensor<[20,1024],f32>, !torch.vtensor<[1,1024],f32>, !torch.int -> !torch.vtensor<[20,1024],f32>
  return %30 : !torch.vtensor<[20,1024],f32>
}

// -----

// LayoutLMv3 relative positions: the transposed weight is a lookup table.
// CHECK-LABEL: func.func @layoutlmv3_positions(
// CHECK-SAME: %[[W:[a-z0-9]+]]: tensor<12x32xf32>, %{{.*}}: tensor<1x16x16xi64>)
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[W]] : tensor<12x32xf32>) outs({{.*}} : tensor<32x12xf32>) {perm = [1, 0]}
// CHECK: hip.gather({{.*}}) ins(%[[T]],
// CHECK-NOT: torch.
func.func @layoutlmv3_positions(%20: !torch.vtensor<[12,32],f32>, %19: !torch.vtensor<[1,16,16],si64>) -> !torch.vtensor<[1,12,16,16],f32> {
  %21 = torch.aten.t %20 : !torch.vtensor<[12,32],f32> -> !torch.vtensor<[32,12],f32>
  %22 = torch.prim.ListConstruct %19 : (!torch.vtensor<[1,16,16],si64>) -> !torch.list<optional<vtensor>>
  %23 = torch.aten.index.Tensor %21, %22 : !torch.vtensor<[32,12],f32>, !torch.list<optional<vtensor>> -> !torch.vtensor<[1,16,16,12],f32>
  %int0_39 = torch.constant.int 0
  %int3 = torch.constant.int 3
  %int1_40 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %24 = torch.prim.ListConstruct %int0_39, %int3, %int1_40, %int2 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %25 = torch.aten.permute %23, %24 : !torch.vtensor<[1,16,16,12],f32>, !torch.list<int> -> !torch.vtensor<[1,12,16,16],f32>
  return %25 : !torch.vtensor<[1,12,16,16],f32>
}

// -----

// Mistral 3 patch merger.
// CHECK-LABEL: func.func @mistral3_patches(
// CHECK: %[[V:.*]] = tensor.expand_shape {{.*}} into tensor<4096x6xf32>
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[V]] : tensor<4096x6xf32>) outs({{.*}} : tensor<6x4096xf32>) {perm = [1, 0]}
// CHECK: hip.gemm({{.*}}) ins(%[[T]],
// CHECK-NOT: torch.
func.func @mistral3_patches(%12: !torch.vtensor<[1,4096,6],f32>, %18: !torch.vtensor<[1024,4096],f32>) -> !torch.vtensor<[6,1024],f32> {
  %int4096 = torch.constant.int 4096
  %int-1 = torch.constant.int -1
  %13 = torch.prim.ListConstruct %int4096, %int-1 : (!torch.int, !torch.int) -> !torch.list<int>
  %14 = torch.aten.view %12, %13 : !torch.vtensor<[1,4096,6],f32>, !torch.list<int> -> !torch.vtensor<[4096,6],f32>
  %15 = torch.aten.t %14 : !torch.vtensor<[4096,6],f32> -> !torch.vtensor<[6,4096],f32>
  %16 = torch.prim.ListConstruct %15 : (!torch.vtensor<[6,4096],f32>) -> !torch.list<vtensor>
  %int0_10 = torch.constant.int 0
  %17 = torch.aten.cat %16, %int0_10 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[6,4096],f32>
  %none = torch.constant.none
  %19 = torch.aten.linear %17, %18, %none : !torch.vtensor<[6,4096],f32>, !torch.vtensor<[1024,4096],f32>, !torch.none -> !torch.vtensor<[6,1024],f32>
  return %19 : !torch.vtensor<[6,1024],f32>
}

// -----

// A vector and a scalar stay as they are.
// CHECK-LABEL: func.func @vector_and_scalar(
// CHECK-SAME: %[[V:[a-z0-9]+]]: tensor<?xf32>, %[[S:[a-z0-9]+]]: tensor<i64>)
// CHECK-NEXT: return %[[V]], %[[S]]
func.func @vector_and_scalar(%v: !torch.vtensor<[?],f32>, %s: !torch.vtensor<[],si64>) -> (!torch.vtensor<[?],f32>, !torch.vtensor<[],si64>) {
  %0 = torch.aten.t %v : !torch.vtensor<[?],f32> -> !torch.vtensor<[?],f32>
  %1 = torch.aten.t %s : !torch.vtensor<[],si64> -> !torch.vtensor<[],si64>
  return %0, %1 : !torch.vtensor<[?],f32>, !torch.vtensor<[],si64>
}
