// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --resolve-shaped-type-result-dims | FileCheck %s --check-prefix=SHAPE
// RUN: hip-mlir-opt %s --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" | FileCheck %s --check-prefix=BUFFER

// M comes from the activation, not the destination or the packed row length.
// SHAPE-LABEL: func.func @dynamic_rows(
// SHAPE-SAME: %[[A:[^:]+]]: tensor<?x256xf16>
// SHAPE-DAG: %[[N:.+]] = arith.constant 65 : index
// SHAPE-DAG: %[[ZERO:.+]] = arith.constant 0 : index
// SHAPE: %[[M:.+]] = tensor.dim %[[A]], %[[ZERO]] : tensor<?x256xf16>
// SHAPE: return %[[M]], %[[N]]
func.func @dynamic_rows(%ctx: !hip.context, %a: tensor<?x256xf16>,
                        %weights: tensor<65x144xui8>, %init: tensor<?x65xf32>) -> (index, index) {
  %r = hip.matmul_packed(%ctx) ins(%a, %weights : tensor<?x256xf16>, tensor<65x144xui8>)
         outs(%init : tensor<?x65xf32>) {encoding = "q4_K", encoding_version = 1 : i64,
         group_size = 256 : i64, K = 256 : i64, N = 65 : i64} : tensor<?x65xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %m = tensor.dim %r, %c0 : tensor<?x65xf32>
  %n = tensor.dim %r, %c1 : tensor<?x65xf32>
  return %m, %n : index, index
}

// Both q4_0 and q4_K take 144 bytes per row at K=256. The encoding and
// native block size must survive bufferization, not be inferred from bytes.
// BUFFER-LABEL: func.func @decode(
// BUFFER-SAME: %[[CTX:[^:]+]]: !hip.context, %[[A:[^:]+]]: memref<1x256xf32>, %[[B:[^:]+]]: memref<65x144xi8>
// BUFFER: %[[OUT:.+]] = memref.alloc() {{.*}}: memref<1x65xf16>
// BUFFER: hip.matmul_packed(%[[CTX]]) ins(%[[A]], %[[B]] : memref<1x256xf32>, memref<65x144xi8>) outs(%[[OUT]] : memref<1x65xf16>)
// BUFFER-SAME: arithmetic = #hip.arithmetic<f16_operands_f32_accumulate>
// BUFFER-SAME: encoding = "q4_0"{{.*}}group_size = 32
// BUFFER: return %[[OUT]] : memref<1x65xf16>
func.func @decode(%ctx: !hip.context, %a: tensor<1x256xf32>,
                  %weights: tensor<65x144xi8>) -> tensor<1x65xf16> {
  %init = tensor.empty() : tensor<1x65xf16>
  %r = hip.matmul_packed(%ctx) ins(%a, %weights : tensor<1x256xf32>, tensor<65x144xi8>)
         outs(%init : tensor<1x65xf16>) {encoding = "q4_0", encoding_version = 1 : i64,
         group_size = 32 : i64, K = 256 : i64, N = 65 : i64,
         arithmetic = #hip.arithmetic<f16_operands_f32_accumulate>} : tensor<1x65xf16>
  return %r : tensor<1x65xf16>
}

// The activation remains live after the multiply. Bufferization must allocate
// a separate destination and need not copy the old contents into it.
// BUFFER-LABEL: func.func @preserve_activation(
// BUFFER-SAME: %[[CTX:[^:]+]]: !hip.context, %[[A:[^:]+]]: memref<1x256xf32>, %[[B:[^:]+]]: memref<256x66xui8>
// BUFFER: %[[OUT:.+]] = memref.alloc() {{.*}}: memref<1x256xf32>
// BUFFER-NOT: memref.copy
// BUFFER: hip.matmul_packed(%[[CTX]]) ins(%[[A]], %[[B]] : memref<1x256xf32>, memref<256x66xui8>) outs(%[[OUT]] : memref<1x256xf32>)
// BUFFER-SAME: encoding = "iq2_xxs"
// BUFFER: return %[[OUT]], %[[A]]
func.func @preserve_activation(%ctx: !hip.context, %a: tensor<1x256xf32>,
                               %weights: tensor<256x66xui8>) -> (tensor<1x256xf32>, tensor<1x256xf32>) {
  %r = hip.matmul_packed(%ctx) ins(%a, %weights : tensor<1x256xf32>, tensor<256x66xui8>)
         outs(%a : tensor<1x256xf32>) {encoding = "iq2_xxs", encoding_version = 1 : i64,
         group_size = 256 : i64, K = 256 : i64, N = 256 : i64} : tensor<1x256xf32>
  return %r, %a : tensor<1x256xf32>, tensor<1x256xf32>
}

// The destination can acquire a static M before the activation does.
// SHAPE-LABEL: func.func @refined_destination(
// SHAPE: hip.matmul_packed({{.*}}) ins({{.*}} : tensor<?x256xf16>, tensor<65x144xi8>) outs({{.*}} : tensor<4x65xf32>)
func.func @refined_destination(%ctx: !hip.context, %a: tensor<?x256xf16>,
                               %b: tensor<65x144xi8>, %y: tensor<4x65xf32>) -> tensor<4x65xf32> {
  %r = hip.matmul_packed(%ctx) ins(%a, %b : tensor<?x256xf16>, tensor<65x144xi8>)
         outs(%y : tensor<4x65xf32>) {K = 256 : i64, N = 65 : i64, encoding = "q4_0",
         encoding_version = 1 : i64, group_size = 32 : i64} : tensor<4x65xf32>
  return %r : tensor<4x65xf32>
}

// If only the activation has been refined, reification still knows M.
// SHAPE-LABEL: func.func @refined_activation(
// SHAPE: %[[FOUR:.+]] = arith.constant 4 : index
// SHAPE: return %[[FOUR]] : index
func.func @refined_activation(%ctx: !hip.context, %a: tensor<4x256xf16>,
                              %b: tensor<65x144xi8>, %y: tensor<?x65xf32>) -> index {
  %r = hip.matmul_packed(%ctx) ins(%a, %b : tensor<4x256xf16>, tensor<65x144xi8>)
         outs(%y : tensor<?x65xf32>) {K = 256 : i64, N = 65 : i64, encoding = "q4_0",
         encoding_version = 1 : i64, group_size = 32 : i64} : tensor<?x65xf32>
  %zero = arith.constant 0 : index
  %m = tensor.dim %r, %zero : tensor<?x65xf32>
  return %m : index
}

// Even on its last use, a writable activation is read by the multiply.
// BUFFER-LABEL: func.func @last_use_activation(
// BUFFER-SAME: %[[CTX:[^:]+]]: !hip.context, %[[A:[^:]+]]: memref<1x256xf32>, %[[B:[^:]+]]: memref<256x66xui8>
// BUFFER: %[[OUT:.+]] = memref.alloc() {{.*}}: memref<1x256xf32>
// BUFFER-NOT: memref.copy
// BUFFER: hip.matmul_packed(%[[CTX]]) ins(%[[A]], %[[B]] : memref<1x256xf32>, memref<256x66xui8>) outs(%[[OUT]] : memref<1x256xf32>)
// BUFFER: return %[[OUT]] : memref<1x256xf32>
func.func @last_use_activation(%ctx: !hip.context, %activation: memref<1x256xf32>,
                               %b: tensor<256x66xui8>) -> tensor<1x256xf32> {
  %a = bufferization.to_tensor %activation restrict writable : memref<1x256xf32> to tensor<1x256xf32>
  %r = hip.matmul_packed(%ctx) ins(%a, %b : tensor<1x256xf32>, tensor<256x66xui8>)
         outs(%a : tensor<1x256xf32>) {K = 256 : i64, N = 256 : i64, encoding = "iq2_xxs",
         encoding_version = 1 : i64, group_size = 256 : i64} : tensor<1x256xf32>
  return %r : tensor<1x256xf32>
}
