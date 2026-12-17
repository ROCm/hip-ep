// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// DequantizeLinear -> layer norm -> QuantizeLinear over the last axis becomes
// one hip.qlayer_norm that reads and writes the 8-bit tensors directly. A
// quantize behind the norm is folded only when it is the only reader of the
// normalized output.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @both_sides
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x64x576xi8>, %[[G:.*]]: tensor<576xf32>, %[[B:.*]]: tensor<576xf32>)
// CHECK-NOT: hip.dequantize_linear
// CHECK-NOT: hip.quantize_linear
// CHECK-NOT: hip.layer_norm
// CHECK:     %[[QO:.*]] = tensor.empty() : tensor<1x64x576xi8>
// CHECK:     %[[N:.*]] = hip.qlayer_norm(%[[CTX]]) ins(%[[X]], %[[G]] : tensor<1x64x576xi8>, tensor<576xf32>, beta %[[B]] : tensor<576xf32>) outs(%[[QO]] : tensor<1x64x576xi8>) {epsilon = 9.99999997E-7 : f32, input_scale = 5.000000e-02 : f32, input_zp = -2 : i64, output_scale = 1.000000e-01 : f32, output_zp = 5 : i64}
// CHECK:     return %[[N]]
func.func @both_sides(%ctx: !hip.context, %x: tensor<1x64x576xi8>,
                      %gamma: tensor<576xf32>, %beta: tensor<576xf32>) -> tensor<1x64x576xi8> {
  %in_s = hip.constant {value = dense<5.000000e-02> : tensor<f32>} : tensor<f32>
  %in_z = hip.constant {value = dense<-2> : tensor<i8>} : tensor<i8>
  %out_s = hip.constant {value = dense<1.000000e-01> : tensor<f32>} : tensor<f32>
  %out_z = hip.constant {value = dense<5> : tensor<i8>} : tensor<i8>
  %e0 = tensor.empty() : tensor<1x64x576xf32>
  %dq = hip.dequantize_linear(%ctx)
      ins(%x, %in_s : tensor<1x64x576xi8>, tensor<f32>)
      zero_point(%in_z : tensor<i8>)
      outs(%e0 : tensor<1x64x576xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x64x576xf32>
  %e1 = tensor.empty() : tensor<1x64x576xf32>
  %n = hip.layer_norm(%ctx) ins(%dq, %gamma, %beta : tensor<1x64x576xf32>, tensor<576xf32>, tensor<576xf32>)
      outs(%e1 : tensor<1x64x576xf32>) {axis = -1 : i64, epsilon = 9.99999997E-7 : f32, stash_type = 1 : i64} : tensor<1x64x576xf32>
  %e2 = tensor.empty() : tensor<1x64x576xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%n, %out_s : tensor<1x64x576xf32>, tensor<f32>)
      zero_point(%out_z : tensor<i8>)
      outs(%e2 : tensor<1x64x576xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x64x576xi8>
  return %q : tensor<1x64x576xi8>
}

// -----

// The normalized output is also read as fp32: only the dequantize is folded.
// CHECK-LABEL: func.func @dequantize_only
// CHECK-NOT: hip.dequantize_linear
// CHECK: hip.qlayer_norm(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<8x128xi8>, tensor<128xf32>) outs(%{{.*}} : tensor<8x128xf32>) {epsilon = 9.99999974E-6 : f32, input_scale = 2.500000e-01 : f32, input_zp = 0 : i64}
// CHECK: hip.quantize_linear
func.func @dequantize_only(%ctx: !hip.context, %x: tensor<8x128xi8>,
    %gamma: tensor<128xf32>) -> (tensor<8x128xi8>, tensor<8x128xf32>) {
  %s = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<8x128xf32>
  %dq = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<8x128xi8>, tensor<f32>)
      outs(%e0 : tensor<8x128xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<8x128xf32>
  %e1 = tensor.empty() : tensor<8x128xf32>
  %n = hip.layer_norm(%ctx) ins(%dq, %gamma : tensor<8x128xf32>, tensor<128xf32>)
      outs(%e1 : tensor<8x128xf32>) {axis = -1 : i64, epsilon = 9.99999974E-6 : f32, stash_type = 1 : i64} : tensor<8x128xf32>
  %e2 = tensor.empty() : tensor<8x128xi8>
  %q = hip.quantize_linear(%ctx) ins(%n, %s : tensor<8x128xf32>, tensor<f32>)
      outs(%e2 : tensor<8x128xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64, saturate = 1 : i64} : tensor<8x128xi8>
  return %q, %n : tensor<8x128xi8>, tensor<8x128xf32>
}

// -----

// A layer norm over a leading axis, or one that writes its statistics, is not
// fused.
// CHECK-LABEL: func.func @keeps_stats_output
// CHECK-NOT: hip.qlayer_norm
// CHECK: hip.layer_norm
func.func @keeps_stats_output(%ctx: !hip.context, %x: tensor<8x128xi8>,
    %gamma: tensor<128xf32>) -> (tensor<8x128xf32>, tensor<8x1xf32>) {
  %s = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<8x128xf32>
  %dq = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<8x128xi8>, tensor<f32>)
      outs(%e0 : tensor<8x128xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<8x128xf32>
  %e1 = tensor.empty() : tensor<8x128xf32>
  %e2 = tensor.empty() : tensor<8x1xf32>
  %n:2 = hip.layer_norm(%ctx) ins(%dq, %gamma : tensor<8x128xf32>, tensor<128xf32>)
      outs(%e1, %e2 : tensor<8x128xf32>, tensor<8x1xf32>) {axis = -1 : i64, epsilon = 9.99999974E-6 : f32, stash_type = 1 : i64} : tensor<8x128xf32>, tensor<8x1xf32>
  return %n#0, %n#1 : tensor<8x128xf32>, tensor<8x1xf32>
}
