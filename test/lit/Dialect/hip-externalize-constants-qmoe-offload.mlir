// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' %t/experts.mlir | FileCheck %s
// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' %t/mixed.mlir 2>&1 | FileCheck %s --check-prefix=MIXED
// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true qmoe-expert-offload=false' %t/experts.mlir | FileCheck %s --check-prefix=OFF
// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' %t/shared.mlir | FileCheck %s --check-prefix=SHARED
// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' %t/zp.mlir | FileCheck %s --check-prefix=ZP

// CHECK: module attributes
// CHECK-SAME: hipdnn.constant_source_kinds = array<i32: 4, 4, 4, 4, 4, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2>
// OFF: module attributes
// OFF-SAME: hipdnn.constant_source_kinds = array<i32: 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2>
// OFF-NOT: disk_resident
// MIXED: warning: hip.qmoe expert layouts differ; expert offload is disabled and all expert tables stay in GPU memory
// MIXED: module attributes
// MIXED-SAME: hipdnn.constant_source_kinds = array<i32: 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2>
// SHARED: module attributes
// SHARED-SAME: hipdnn.constant_source_kinds = array<i32: 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2>
// ZP: module attributes
// ZP-SAME: hipdnn.constant_source_kinds = array<i32: 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4>

//--- experts.mlir
// @b's zero points are not file constants, and @c also returns its fc1
// weights, so both keep all of their experts on the GPU.
func.func @experts(%ctx: !hip.context, %x: tensor<1x2x64xf16>,
                   %r: tensor<2x4xf16>, %zp1: tensor<4x64x1xui8>,
                   %zp2: tensor<4x64x1xui8>, %out: tensor<1x2x64xf16>)
    -> (tensor<1x2x64xf16>, tensor<1x2x64xf16>, tensor<1x2x64xf16>,
        tensor<4x64x16xui8>) {
  %a1w = hip.constant {location = "/m/w.data", offset = 0 : i64, size = 4096 : i64} : tensor<4x64x16xui8>
  %a1s = hip.constant {location = "/m/w.data", offset = 4096 : i64, size = 1024 : i64} : tensor<4x64x2xf16>
  %a1b = hip.constant {location = "/m/w.data", offset = 5120 : i64, size = 512 : i64} : tensor<4x64xf16>
  %a2w = hip.constant {location = "/m/w.data", offset = 5632 : i64, size = 2048 : i64} : tensor<4x64x8xui8>
  %a2s = hip.constant {location = "/m/w.data", offset = 7680 : i64, size = 512 : i64} : tensor<4x64x1xf16>
  %a2b = hip.constant {location = "/m/w.data", offset = 8192 : i64, size = 512 : i64} : tensor<4x64xf16>
  %a = hip.qmoe(%ctx) ins(%x, %r, %a1w, %a1s, %a2w, %a2s : tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_bias(%a1b : tensor<4x64xf16>) fc2_bias(%a2b : tensor<4x64xf16>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>

  %b1w = hip.constant {location = "/m/w.data", offset = 8704 : i64, size = 4096 : i64} : tensor<4x64x16xui8>
  %b1s = hip.constant {location = "/m/w.data", offset = 12800 : i64, size = 1024 : i64} : tensor<4x64x2xf16>
  %b1b = hip.constant {location = "/m/w.data", offset = 13824 : i64, size = 512 : i64} : tensor<4x64xf16>
  %b2w = hip.constant {location = "/m/w.data", offset = 14336 : i64, size = 2048 : i64} : tensor<4x64x8xui8>
  %b2s = hip.constant {location = "/m/w.data", offset = 16384 : i64, size = 512 : i64} : tensor<4x64x1xf16>
  %b2b = hip.constant {location = "/m/w.data", offset = 16896 : i64, size = 512 : i64} : tensor<4x64xf16>
  %b = hip.qmoe(%ctx) ins(%x, %r, %b1w, %b1s, %b2w, %b2s : tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_bias(%b1b : tensor<4x64xf16>) fc2_bias(%b2b : tensor<4x64xf16>)
      fc1_zero_points(%zp1 : tensor<4x64x1xui8>) fc2_zero_points(%zp2 : tensor<4x64x1xui8>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>

  %c1w = hip.constant {location = "/m/w.data", offset = 17408 : i64, size = 4096 : i64} : tensor<4x64x16xui8>
  %c1s = hip.constant {location = "/m/w.data", offset = 21504 : i64, size = 1024 : i64} : tensor<4x64x2xf16>
  %c1b = hip.constant {location = "/m/w.data", offset = 22528 : i64, size = 512 : i64} : tensor<4x64xf16>
  %c2w = hip.constant {location = "/m/w.data", offset = 23040 : i64, size = 2048 : i64} : tensor<4x64x8xui8>
  %c2s = hip.constant {location = "/m/w.data", offset = 25088 : i64, size = 512 : i64} : tensor<4x64x1xf16>
  %c2b = hip.constant {location = "/m/w.data", offset = 25600 : i64, size = 512 : i64} : tensor<4x64xf16>
  %c = hip.qmoe(%ctx) ins(%x, %r, %c1w, %c1s, %c2w, %c2s : tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_bias(%c1b : tensor<4x64xf16>) fc2_bias(%c2b : tensor<4x64xf16>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>
  return %a, %b, %c, %c1w : tensor<1x2x64xf16>, tensor<1x2x64xf16>, tensor<1x2x64xf16>, tensor<4x64x16xui8>
}

//--- mixed.mlir
// The two QMoEs have different expert counts, so neither is offloaded.
func.func @mixed(%ctx: !hip.context, %x: tensor<1x2x64xf16>,
                 %r4: tensor<2x4xf16>, %r8: tensor<2x8xf16>,
                 %out: tensor<1x2x64xf16>)
    -> (tensor<1x2x64xf16>, tensor<1x2x64xf16>) {
  %a1w = hip.constant {location = "/m/w.data", offset = 0 : i64, size = 4096 : i64} : tensor<4x64x16xui8>
  %a1s = hip.constant {location = "/m/w.data", offset = 4096 : i64, size = 1024 : i64} : tensor<4x64x2xf16>
  %a1b = hip.constant {location = "/m/w.data", offset = 5120 : i64, size = 512 : i64} : tensor<4x64xf16>
  %a2w = hip.constant {location = "/m/w.data", offset = 5632 : i64, size = 2048 : i64} : tensor<4x64x8xui8>
  %a2s = hip.constant {location = "/m/w.data", offset = 7680 : i64, size = 512 : i64} : tensor<4x64x1xf16>
  %a2b = hip.constant {location = "/m/w.data", offset = 8192 : i64, size = 512 : i64} : tensor<4x64xf16>
  %a = hip.qmoe(%ctx) ins(%x, %r4, %a1w, %a1s, %a2w, %a2s : tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_bias(%a1b : tensor<4x64xf16>) fc2_bias(%a2b : tensor<4x64xf16>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>
  %b1w = hip.constant {location = "/m/w.data", offset = 8704 : i64, size = 8192 : i64} : tensor<8x64x16xui8>
  %b1s = hip.constant {location = "/m/w.data", offset = 16896 : i64, size = 2048 : i64} : tensor<8x64x2xf16>
  %b1b = hip.constant {location = "/m/w.data", offset = 18944 : i64, size = 1024 : i64} : tensor<8x64xf16>
  %b2w = hip.constant {location = "/m/w.data", offset = 19968 : i64, size = 4096 : i64} : tensor<8x64x8xui8>
  %b2s = hip.constant {location = "/m/w.data", offset = 24064 : i64, size = 1024 : i64} : tensor<8x64x1xf16>
  %b2b = hip.constant {location = "/m/w.data", offset = 25088 : i64, size = 1024 : i64} : tensor<8x64xf16>
  %b = hip.qmoe(%ctx) ins(%x, %r8, %b1w, %b1s, %b2w, %b2s : tensor<1x2x64xf16>, tensor<2x8xf16>, tensor<8x64x16xui8>, tensor<8x64x2xf16>, tensor<8x64x8xui8>, tensor<8x64x1xf16>)
      fc1_bias(%b1b : tensor<8x64xf16>) fc2_bias(%b2b : tensor<8x64xf16>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>
  return %a, %b : tensor<1x2x64xf16>, tensor<1x2x64xf16>
}

//--- shared.mlir
// @a and @b share their fc1 / fc2 bias and are offloaded together. @c shares
// its bias with @d, whose zero points are not file constants, so both keep
// their experts on the GPU.
func.func @shared(%ctx: !hip.context, %x: tensor<1x2x64xf16>,
                  %r: tensor<2x4xf16>, %zp1: tensor<4x64x1xui8>,
                  %zp2: tensor<4x64x1xui8>, %out: tensor<1x2x64xf16>)
    -> (tensor<1x2x64xf16>, tensor<1x2x64xf16>, tensor<1x2x64xf16>,
        tensor<1x2x64xf16>) {
  %s1b = hip.constant {location = "/m/w.data", offset = 0 : i64, size = 512 : i64} : tensor<4x64xf16>
  %s2b = hip.constant {location = "/m/w.data", offset = 512 : i64, size = 512 : i64} : tensor<4x64xf16>
  %a1w = hip.constant {location = "/m/w.data", offset = 1024 : i64, size = 4096 : i64} : tensor<4x64x16xui8>
  %a1s = hip.constant {location = "/m/w.data", offset = 5120 : i64, size = 1024 : i64} : tensor<4x64x2xf16>
  %a2w = hip.constant {location = "/m/w.data", offset = 6144 : i64, size = 2048 : i64} : tensor<4x64x8xui8>
  %a2s = hip.constant {location = "/m/w.data", offset = 8192 : i64, size = 512 : i64} : tensor<4x64x1xf16>
  %a = hip.qmoe(%ctx) ins(%x, %r, %a1w, %a1s, %a2w, %a2s : tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_bias(%s1b : tensor<4x64xf16>) fc2_bias(%s2b : tensor<4x64xf16>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>

  %b1w = hip.constant {location = "/m/w.data", offset = 8704 : i64, size = 4096 : i64} : tensor<4x64x16xui8>
  %b1s = hip.constant {location = "/m/w.data", offset = 12800 : i64, size = 1024 : i64} : tensor<4x64x2xf16>
  %b2w = hip.constant {location = "/m/w.data", offset = 13824 : i64, size = 2048 : i64} : tensor<4x64x8xui8>
  %b2s = hip.constant {location = "/m/w.data", offset = 15872 : i64, size = 512 : i64} : tensor<4x64x1xf16>
  %b = hip.qmoe(%ctx) ins(%x, %r, %b1w, %b1s, %b2w, %b2s : tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_bias(%s1b : tensor<4x64xf16>) fc2_bias(%s2b : tensor<4x64xf16>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>

  %t1b = hip.constant {location = "/m/w.data", offset = 16384 : i64, size = 512 : i64} : tensor<4x64xf16>
  %t2b = hip.constant {location = "/m/w.data", offset = 16896 : i64, size = 512 : i64} : tensor<4x64xf16>
  %c1w = hip.constant {location = "/m/w.data", offset = 17408 : i64, size = 4096 : i64} : tensor<4x64x16xui8>
  %c1s = hip.constant {location = "/m/w.data", offset = 21504 : i64, size = 1024 : i64} : tensor<4x64x2xf16>
  %c2w = hip.constant {location = "/m/w.data", offset = 22528 : i64, size = 2048 : i64} : tensor<4x64x8xui8>
  %c2s = hip.constant {location = "/m/w.data", offset = 24576 : i64, size = 512 : i64} : tensor<4x64x1xf16>
  %c = hip.qmoe(%ctx) ins(%x, %r, %c1w, %c1s, %c2w, %c2s : tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_bias(%t1b : tensor<4x64xf16>) fc2_bias(%t2b : tensor<4x64xf16>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>

  %d1w = hip.constant {location = "/m/w.data", offset = 25088 : i64, size = 4096 : i64} : tensor<4x64x16xui8>
  %d1s = hip.constant {location = "/m/w.data", offset = 29184 : i64, size = 1024 : i64} : tensor<4x64x2xf16>
  %d2w = hip.constant {location = "/m/w.data", offset = 30208 : i64, size = 2048 : i64} : tensor<4x64x8xui8>
  %d2s = hip.constant {location = "/m/w.data", offset = 32256 : i64, size = 512 : i64} : tensor<4x64x1xf16>
  %d = hip.qmoe(%ctx) ins(%x, %r, %d1w, %d1s, %d2w, %d2s : tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_bias(%t1b : tensor<4x64xf16>) fc2_bias(%t2b : tensor<4x64xf16>)
      fc1_zero_points(%zp1 : tensor<4x64x1xui8>) fc2_zero_points(%zp2 : tensor<4x64x1xui8>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>
  return %a, %b, %c, %d : tensor<1x2x64xf16>, tensor<1x2x64xf16>, tensor<1x2x64xf16>, tensor<1x2x64xf16>
}

//--- zp.mlir
func.func @zp(%ctx: !hip.context, %x: tensor<1x2x64xf16>,
              %r: tensor<2x4xf16>, %out: tensor<1x2x64xf16>)
    -> (tensor<1x2x64xf16>, tensor<1x2x64xf16>) {
  %a1w = hip.constant {location = "/m/w.data", offset = 0 : i64, size = 4096 : i64} : tensor<4x64x16xui8>
  %a1s = hip.constant {location = "/m/w.data", offset = 4096 : i64, size = 1024 : i64} : tensor<4x64x2xf16>
  %a1b = hip.constant {location = "/m/w.data", offset = 5120 : i64, size = 512 : i64} : tensor<4x64xf16>
  %a2w = hip.constant {location = "/m/w.data", offset = 5632 : i64, size = 2048 : i64} : tensor<4x64x8xui8>
  %a2s = hip.constant {location = "/m/w.data", offset = 7680 : i64, size = 512 : i64} : tensor<4x64x1xf16>
  %a2b = hip.constant {location = "/m/w.data", offset = 8192 : i64, size = 512 : i64} : tensor<4x64xf16>
  %a1z = hip.constant {location = "/m/w.data", offset = 8704 : i64, size = 256 : i64} : tensor<4x64x1xui8>
  %a2z = hip.constant {location = "/m/w.data", offset = 8960 : i64, size = 256 : i64} : tensor<4x64x1xui8>
  %a = hip.qmoe(%ctx) ins(%x, %r, %a1w, %a1s, %a2w, %a2s : tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_bias(%a1b : tensor<4x64xf16>) fc2_bias(%a2b : tensor<4x64xf16>)
      fc1_zero_points(%a1z : tensor<4x64x1xui8>) fc2_zero_points(%a2z : tensor<4x64x1xui8>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>

  %b1w = hip.constant {location = "/m/w.data", offset = 9216 : i64, size = 4096 : i64} : tensor<4x64x16xui8>
  %b1s = hip.constant {location = "/m/w.data", offset = 13312 : i64, size = 1024 : i64} : tensor<4x64x2xf16>
  %b1b = hip.constant {location = "/m/w.data", offset = 14336 : i64, size = 512 : i64} : tensor<4x64xf16>
  %b2w = hip.constant {location = "/m/w.data", offset = 14848 : i64, size = 2048 : i64} : tensor<4x64x8xui8>
  %b2s = hip.constant {location = "/m/w.data", offset = 16896 : i64, size = 512 : i64} : tensor<4x64x1xf16>
  %b2b = hip.constant {location = "/m/w.data", offset = 17408 : i64, size = 512 : i64} : tensor<4x64xf16>
  %b1z = hip.constant {location = "/m/w.data", offset = 17920 : i64, size = 256 : i64} : tensor<4x64x1xui8>
  %b2z = hip.constant {location = "/m/w.data", offset = 18176 : i64, size = 256 : i64} : tensor<4x64x1xui8>
  %b = hip.qmoe(%ctx) ins(%x, %r, %b1w, %b1s, %b2w, %b2s : tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>, tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
      fc1_bias(%b1b : tensor<4x64xf16>) fc2_bias(%b2b : tensor<4x64xf16>)
      fc1_zero_points(%b1z : tensor<4x64x1xui8>) fc2_zero_points(%b2z : tensor<4x64x1xui8>)
      outs(%out : tensor<1x2x64xf16>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64} : tensor<1x2x64xf16>
  return %a, %b : tensor<1x2x64xf16>, tensor<1x2x64xf16>
}
