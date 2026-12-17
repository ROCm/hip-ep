// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The DequantizeLinear on the skip of a skip layer norm, and the
// QuantizeLinear that is the only reader of its normalized output, fold into
// hip.qskip_layer_norm. The residual sum stays an fp32 output.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @both_sides
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[R:.*]]: tensor<1x64x576xf32>, %[[X:.*]]: tensor<1x64x576xi8>, %[[G:.*]]: tensor<576xf32>, %[[B:.*]]: tensor<576xf32>)
// CHECK-NOT: hip.dequantize_linear
// CHECK-NOT: hip.quantize_linear
// CHECK-NOT: hip.skip_layer_norm
// CHECK:     %[[QO:.*]] = tensor.empty() : tensor<1x64x576xi8>
// CHECK:     %[[N:.*]]:2 = hip.qskip_layer_norm(%[[CTX]]) ins(%[[R]], %[[X]], %[[G]] : tensor<1x64x576xf32>, tensor<1x64x576xi8>, tensor<576xf32>, beta %[[B]] : tensor<576xf32>) outs(%[[QO]], %{{.*}} : tensor<1x64x576xi8>, tensor<1x64x576xf32>) {epsilon = 9.99999997E-7 : f32, output_scale = 1.000000e-01 : f32, output_zp = 5 : i64, round_sum, skip_scale = 5.000000e-02 : f32, skip_zp = -2 : i64}
// CHECK:     return %[[N]]#0, %[[N]]#1
func.func @both_sides(%ctx: !hip.context, %res: tensor<1x64x576xf32>,
                      %x: tensor<1x64x576xi8>, %gamma: tensor<576xf32>,
                      %beta: tensor<576xf32>) -> (tensor<1x64x576xi8>, tensor<1x64x576xf32>) {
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
  %e2 = tensor.empty() : tensor<1x64x576xf32>
  %n:2 = hip.skip_layer_norm(%ctx)
      ins(%res, %dq, %gamma : tensor<1x64x576xf32>, tensor<1x64x576xf32>, tensor<576xf32>,
          beta %beta : tensor<576xf32>)
      outs(%e1, %e2 : tensor<1x64x576xf32>, tensor<1x64x576xf32>)
      {epsilon = 9.99999997E-7 : f32, round_sum} : tensor<1x64x576xf32>, tensor<1x64x576xf32>
  %e3 = tensor.empty() : tensor<1x64x576xi8>
  %q = hip.quantize_linear(%ctx)
      ins(%n#0, %out_s : tensor<1x64x576xf32>, tensor<f32>)
      zero_point(%out_z : tensor<i8>)
      outs(%e3 : tensor<1x64x576xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x64x576xi8>
  return %q, %n#1 : tensor<1x64x576xi8>, tensor<1x64x576xf32>
}

// -----

// The normalized output is also read as fp32: only the dequantize is folded,
// and no output quantization attribute is set.
// CHECK-LABEL: func.func @dequantize_only
// CHECK-NOT: hip.dequantize_linear
// CHECK: hip.qskip_layer_norm(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<8x128xf32>, tensor<8x128xi8>, tensor<128xf32>) outs(%{{.*}}, %{{.*}} : tensor<8x128xf32>, tensor<8x128xf32>) {epsilon = 9.99999974E-6 : f32, skip_scale = 2.500000e-01 : f32, skip_zp = 0 : i64}
// CHECK: hip.quantize_linear
func.func @dequantize_only(%ctx: !hip.context, %res: tensor<8x128xf32>,
    %x: tensor<8x128xi8>, %gamma: tensor<128xf32>)
    -> (tensor<8x128xi8>, tensor<8x128xf32>, tensor<8x128xf32>) {
  %s = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<8x128xf32>
  %dq = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<8x128xi8>, tensor<f32>)
      outs(%e0 : tensor<8x128xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<8x128xf32>
  %e1 = tensor.empty() : tensor<8x128xf32>
  %e2 = tensor.empty() : tensor<8x128xf32>
  %n:2 = hip.skip_layer_norm(%ctx)
      ins(%res, %dq, %gamma : tensor<8x128xf32>, tensor<8x128xf32>, tensor<128xf32>)
      outs(%e1, %e2 : tensor<8x128xf32>, tensor<8x128xf32>)
      {epsilon = 9.99999974E-6 : f32} : tensor<8x128xf32>, tensor<8x128xf32>
  %e3 = tensor.empty() : tensor<8x128xi8>
  %q = hip.quantize_linear(%ctx) ins(%n#0, %s : tensor<8x128xf32>, tensor<f32>)
      outs(%e3 : tensor<8x128xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64, saturate = 1 : i64} : tensor<8x128xi8>
  return %q, %n#0, %n#1 : tensor<8x128xi8>, tensor<8x128xf32>, tensor<8x128xf32>
}

// -----

// A row length that is not a multiple of 4 is not fused.
// CHECK-LABEL: func.func @keeps_odd_hidden
// CHECK-NOT: hip.qskip_layer_norm
// CHECK: hip.skip_layer_norm
func.func @keeps_odd_hidden(%ctx: !hip.context, %res: tensor<8x130xf32>,
    %x: tensor<8x130xi8>, %gamma: tensor<130xf32>) -> tensor<8x130xf32> {
  %s = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<8x130xf32>
  %dq = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<8x130xi8>, tensor<f32>)
      outs(%e0 : tensor<8x130xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<8x130xf32>
  %e1 = tensor.empty() : tensor<8x130xf32>
  %n = hip.skip_layer_norm(%ctx)
      ins(%res, %dq, %gamma : tensor<8x130xf32>, tensor<8x130xf32>, tensor<130xf32>)
      outs(%e1 : tensor<8x130xf32>)
      {epsilon = 9.99999974E-6 : f32} : tensor<8x130xf32>
  return %n : tensor<8x130xf32>
}

// -----

// The dequantize also feeds another op: it stays, and so does the norm.
// CHECK-LABEL: func.func @keeps_shared_dequantize
// CHECK-NOT: hip.qskip_layer_norm
// CHECK: hip.skip_layer_norm
func.func @keeps_shared_dequantize(%ctx: !hip.context, %res: tensor<8x128xf32>,
    %x: tensor<8x128xi8>, %gamma: tensor<128xf32>) -> (tensor<8x128xf32>, tensor<8x128xf32>) {
  %s = hip.constant {value = dense<2.500000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<8x128xf32>
  %dq = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<8x128xi8>, tensor<f32>)
      outs(%e0 : tensor<8x128xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<8x128xf32>
  %e1 = tensor.empty() : tensor<8x128xf32>
  %n = hip.skip_layer_norm(%ctx)
      ins(%res, %dq, %gamma : tensor<8x128xf32>, tensor<8x128xf32>, tensor<128xf32>)
      outs(%e1 : tensor<8x128xf32>)
      {epsilon = 9.99999974E-6 : f32} : tensor<8x128xf32>
  return %n, %dq : tensor<8x128xf32>, tensor<8x128xf32>
}
