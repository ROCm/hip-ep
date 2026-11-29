// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// A Qwen3.8-Flash-Next hyper-connection computes its mix weights as
//
//   d = x Wd^T;  u = swish(d[..., :mix] * c) Wu^T
//   y = hyper_connection_pre_mix(x, u)   (sigmoid feature gate)
//   g = d[..., mix:]                      (branch gate)
//
// hip-fusion-transform folds the chain into one hip.hc_dynamic_mix returning
// y and g. Here branches = 2, hidden = 8, mix = 32.

// CHECK-LABEL: func.func @fused
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x?x16xf16>
// CHECK-NOT: hip.swish
// CHECK-NOT: hip.matmul_nbits
// CHECK: %[[R:.*]]:2 = hip.hc_dynamic_mix(%[[CTX]]) ins(%[[X]], {{.*}} : tensor<?x?x16xf16>, tensor<34x1x8xui8>, tensor<34x1xf16>, tensor<16x2x8xui8>, tensor<16x2xf16>)
// CHECK-SAME: outs({{.*}} : tensor<?x?x8xf16>, tensor<?x?x2xf16>)
// CHECK-SAME: block_size = 16 : i64, branches = 2 : i64, hidden = 8 : i64, mix = 32 : i64, reduction_scale = 2.500000e-01 : f32, silu_scale = 2.500000e-01 : f32
// CHECK: %[[GM:.*]] = hip.mul(%[[CTX]]) ins(%[[R]]#1, {{.*}} : tensor<?x?x2xf16>, tensor<f16>)
// CHECK-NOT: hip.hyper_connection_pre_mix
// CHECK: return %[[R]]#0, %[[GM]]
func.func @fused(%ctx: !hip.context, %x: tensor<?x?x16xf16>,
                 %wd: tensor<34x1x8xui8>, %sd: tensor<34x1xf16>,
                 %wu: tensor<16x2x8xui8>, %su: tensor<16x2xf16>)
    -> (tensor<?x?x8xf16>, tensor<?x?x2xf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %b = tensor.dim %x, %c0 : tensor<?x?x16xf16>
  %s = tensor.dim %x, %c1 : tensor<?x?x16xf16>
  %e0 = tensor.empty(%b, %s) : tensor<?x?x34xf16>
  %d = hip.matmul_nbits(%ctx) ins(%x, %wd, %sd : tensor<?x?x16xf16>, tensor<34x1x8xui8>, tensor<34x1xf16>) outs(%e0 : tensor<?x?x34xf16>) {K = 16 : i64, N = 34 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 16 : i64, zp_elem_size = 2 : i64} : tensor<?x?x34xf16>
  %db = tensor.dim %d, %c0 : tensor<?x?x34xf16>
  %ds = tensor.dim %d, %c1 : tensor<?x?x34xf16>
  %a = tensor.extract_slice %d[0, 0, 0] [%db, %ds, 32] [1, 1, 1] : tensor<?x?x34xf16> to tensor<?x?x32xf16>
  %g = tensor.extract_slice %d[0, 0, 32] [%db, %ds, 2] [1, 1, 1] : tensor<?x?x34xf16> to tensor<?x?x2xf16>
  %c = hip.constant {value = dense<2.500000e-01> : tensor<f16>} : tensor<f16>
  // The branch gate is consumed before the pre-mix, as the gate activation
  // is in the model before hyper_connection_post_mix_norm absorbs it.
  %eg = tensor.empty(%db, %ds) : tensor<?x?x2xf16>
  %gm = hip.mul(%ctx) ins(%g, %c : tensor<?x?x2xf16>, tensor<f16>) outs(%eg : tensor<?x?x2xf16>) -> tensor<?x?x2xf16>
  %e1 = tensor.empty(%db, %ds) : tensor<?x?x32xf16>
  %m = hip.mul(%ctx) ins(%a, %c : tensor<?x?x32xf16>, tensor<f16>) outs(%e1 : tensor<?x?x32xf16>) -> tensor<?x?x32xf16>
  %e2 = tensor.empty(%db, %ds) : tensor<?x?x32xf16>
  %sw = hip.swish(%ctx) ins(%m : tensor<?x?x32xf16>) outs(%e2 : tensor<?x?x32xf16>) : tensor<?x?x32xf16>
  // As in the model, the up projection's extents are read off its input.
  %swb = tensor.dim %sw, %c0 : tensor<?x?x32xf16>
  %sws = tensor.dim %sw, %c1 : tensor<?x?x32xf16>
  %e3 = tensor.empty(%swb, %sws) : tensor<?x?x16xf16>
  %u = hip.matmul_nbits(%ctx) ins(%sw, %wu, %su : tensor<?x?x32xf16>, tensor<16x2x8xui8>, tensor<16x2xf16>) outs(%e3 : tensor<?x?x16xf16>) {K = 32 : i64, N = 16 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 16 : i64, zp_elem_size = 2 : i64} : tensor<?x?x16xf16>
  %e4 = tensor.empty(%b, %s) : tensor<?x?x8xf16>
  %y = hip.hyper_connection_pre_mix(%ctx) ins(%x, %u : tensor<?x?x16xf16>, tensor<?x?x16xf16>) outs(%e4 : tensor<?x?x8xf16>) {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature", gate_sigmoid = 1 : i64, hidden = 8 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<?x?x8xf16>
  return %y, %gm : tensor<?x?x8xf16>, tensor<?x?x2xf16>
}

// -----

// The down projection is also a graph output, so the chain stays unfused.

// CHECK-LABEL: func.func @down_escapes
// CHECK-NOT: hip.hc_dynamic_mix
// CHECK: hip.hyper_connection_pre_mix
func.func @down_escapes(%ctx: !hip.context, %x: tensor<?x?x16xf16>,
                        %wd: tensor<34x1x8xui8>, %sd: tensor<34x1xf16>,
                        %wu: tensor<16x2x8xui8>, %su: tensor<16x2xf16>)
    -> (tensor<?x?x8xf16>, tensor<?x?x34xf16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %b = tensor.dim %x, %c0 : tensor<?x?x16xf16>
  %s = tensor.dim %x, %c1 : tensor<?x?x16xf16>
  %e0 = tensor.empty(%b, %s) : tensor<?x?x34xf16>
  %d = hip.matmul_nbits(%ctx) ins(%x, %wd, %sd : tensor<?x?x16xf16>, tensor<34x1x8xui8>, tensor<34x1xf16>) outs(%e0 : tensor<?x?x34xf16>) {K = 16 : i64, N = 34 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 16 : i64, zp_elem_size = 2 : i64} : tensor<?x?x34xf16>
  %a = tensor.extract_slice %d[0, 0, 0] [%b, %s, 32] [1, 1, 1] : tensor<?x?x34xf16> to tensor<?x?x32xf16>
  %c = hip.constant {value = dense<2.500000e-01> : tensor<f16>} : tensor<f16>
  %e1 = tensor.empty(%b, %s) : tensor<?x?x32xf16>
  %m = hip.mul(%ctx) ins(%a, %c : tensor<?x?x32xf16>, tensor<f16>) outs(%e1 : tensor<?x?x32xf16>) -> tensor<?x?x32xf16>
  %e2 = tensor.empty(%b, %s) : tensor<?x?x32xf16>
  %sw = hip.swish(%ctx) ins(%m : tensor<?x?x32xf16>) outs(%e2 : tensor<?x?x32xf16>) : tensor<?x?x32xf16>
  %e3 = tensor.empty(%b, %s) : tensor<?x?x16xf16>
  %u = hip.matmul_nbits(%ctx) ins(%sw, %wu, %su : tensor<?x?x32xf16>, tensor<16x2x8xui8>, tensor<16x2xf16>) outs(%e3 : tensor<?x?x16xf16>) {K = 32 : i64, N = 16 : i64, accuracy_level = 4 : i64, bits = 4 : i64, block_size = 16 : i64, zp_elem_size = 2 : i64} : tensor<?x?x16xf16>
  %e4 = tensor.empty(%b, %s) : tensor<?x?x8xf16>
  %y = hip.hyper_connection_pre_mix(%ctx) ins(%x, %u : tensor<?x?x16xf16>, tensor<?x?x16xf16>) outs(%e4 : tensor<?x?x8xf16>) {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature", gate_sigmoid = 1 : i64, hidden = 8 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<?x?x8xf16>
  return %y, %d : tensor<?x?x8xf16>, tensor<?x?x34xf16>
}
