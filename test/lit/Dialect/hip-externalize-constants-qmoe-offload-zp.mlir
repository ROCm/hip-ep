// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' %s | FileCheck %s

// QMoE expert offload includes the asymmetric fc1/fc2 zero-point tables.
// CHECK: hipdnn.constant_source_kinds = array<i32: 4, 4, 4, 4, 4, 4, 4, 4>
// CHECK-COUNT-8: hip.external_data = {disk_resident
// CHECK: hip.expert_offload_node = array<i64: 0, 1>
module {
  func.func @qmoe(%ctx: !hip.context, %input: tensor<1x2x64xf16>,
                  %router: tensor<2x4xf16>, %output: tensor<1x2x64xf16>)
      -> tensor<1x2x64xf16> {
    %fc1w = hip.constant {location = "/weights.bin", offset = 0 : i64,
                          size = 4096 : i64, symbol_name_hint = "fc1w"}
        : tensor<4x64x16xui8>
    %fc1s = hip.constant {location = "/weights.bin", offset = 4096 : i64,
                          size = 1024 : i64, symbol_name_hint = "fc1s"}
        : tensor<4x64x2xf16>
    %fc1b = hip.constant {location = "/weights.bin", offset = 5120 : i64,
                          size = 512 : i64, symbol_name_hint = "fc1b"}
        : tensor<4x64xf16>
    %fc1z = hip.constant {location = "/weights.bin", offset = 5632 : i64,
                          size = 256 : i64, symbol_name_hint = "fc1z"}
        : tensor<4x64x1xui8>
    %fc2w = hip.constant {location = "/weights.bin", offset = 5888 : i64,
                          size = 2048 : i64, symbol_name_hint = "fc2w"}
        : tensor<4x64x8xui8>
    %fc2s = hip.constant {location = "/weights.bin", offset = 7936 : i64,
                          size = 512 : i64, symbol_name_hint = "fc2s"}
        : tensor<4x64x1xf16>
    %fc2b = hip.constant {location = "/weights.bin", offset = 8448 : i64,
                          size = 512 : i64, symbol_name_hint = "fc2b"}
        : tensor<4x64xf16>
    %fc2z = hip.constant {location = "/weights.bin", offset = 8960 : i64,
                          size = 256 : i64, symbol_name_hint = "fc2z"}
        : tensor<4x64x1xui8>
    %result = hip.qmoe(%ctx)
        ins(%input, %router, %fc1w, %fc1s, %fc2w, %fc2s :
            tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>,
            tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
        fc1_bias(%fc1b : tensor<4x64xf16>)
        fc2_bias(%fc2b : tensor<4x64xf16>)
        fc1_zero_points(%fc1z : tensor<4x64x1xui8>)
        fc2_zero_points(%fc2z : tensor<4x64x1xui8>)
        outs(%output : tensor<1x2x64xf16>)
        {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
         activation_type = "swiglu", block_size = 32 : i64,
         expert_weight_bits = 2 : i64, k = 2 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         swiglu_limit = 10.0 : f32, use_sparse_mixer = 0 : i64}
        : tensor<1x2x64xf16>
    return %result : tensor<1x2x64xf16>
  }
}
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' %s | FileCheck %s

// Offload selection includes both zero-point operands alongside the fc1/fc2
// weights, scales, and biases.
// CHECK: hipdnn.constant_source_kinds = array<i32: 4, 4, 4, 4, 4, 4, 4, 4>
// CHECK-COUNT-8: hip.external_data = {disk_resident
// CHECK: hip.expert_offload_node = array<i64: 0, 1>
module {
  func.func @qmoe(%ctx: !hip.context, %input: tensor<1x2x64xf16>,
                  %router: tensor<2x4xf16>, %output: tensor<1x2x64xf16>)
      -> tensor<1x2x64xf16> {
    %fc1w = hip.constant {location = "/weights.bin", offset = 0 : i64,
                          size = 4096 : i64, symbol_name_hint = "fc1w"}
        : tensor<4x64x16xui8>
    %fc1s = hip.constant {location = "/weights.bin", offset = 4096 : i64,
                          size = 1024 : i64, symbol_name_hint = "fc1s"}
        : tensor<4x64x2xf16>
    %fc1b = hip.constant {location = "/weights.bin", offset = 5120 : i64,
                          size = 512 : i64, symbol_name_hint = "fc1b"}
        : tensor<4x64xf16>
    %fc1z = hip.constant {location = "/weights.bin", offset = 5632 : i64,
                          size = 256 : i64, symbol_name_hint = "fc1z"}
        : tensor<4x64x1xui8>
    %fc2w = hip.constant {location = "/weights.bin", offset = 5888 : i64,
                          size = 2048 : i64, symbol_name_hint = "fc2w"}
        : tensor<4x64x8xui8>
    %fc2s = hip.constant {location = "/weights.bin", offset = 7936 : i64,
                          size = 512 : i64, symbol_name_hint = "fc2s"}
        : tensor<4x64x1xf16>
    %fc2b = hip.constant {location = "/weights.bin", offset = 8448 : i64,
                          size = 512 : i64, symbol_name_hint = "fc2b"}
        : tensor<4x64xf16>
    %fc2z = hip.constant {location = "/weights.bin", offset = 8960 : i64,
                          size = 256 : i64, symbol_name_hint = "fc2z"}
        : tensor<4x64x1xui8>
    %result = hip.qmoe(%ctx)
        ins(%input, %router, %fc1w, %fc1s, %fc2w, %fc2s :
            tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>,
            tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
        fc1_bias(%fc1b : tensor<4x64xf16>)
        fc2_bias(%fc2b : tensor<4x64xf16>)
        fc1_zero_points(%fc1z : tensor<4x64x1xui8>)
        fc2_zero_points(%fc2z : tensor<4x64x1xui8>)
        outs(%output : tensor<1x2x64xf16>)
        {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
         activation_type = "swiglu", block_size = 32 : i64,
         expert_weight_bits = 2 : i64, k = 2 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         swiglu_limit = 10.0 : f32, use_sparse_mixer = 0 : i64}
        : tensor<1x2x64xf16>
    return %result : tensor<1x2x64xf16>
  }
}
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' %s | FileCheck %s

// Every QMoE expert operand, including both zero-point tensors, is streamed.
// CHECK: hipdnn.constant_source_kinds = array<i32: 4, 4, 4, 4, 4, 4, 4, 4>
// CHECK-COUNT-8: hip.external_data = {disk_resident
// CHECK: hip.expert_offload_node = array<i64: 0, 1>
module {
  func.func @qmoe(%ctx: !hip.context, %input: tensor<1x2x64xf16>,
                  %router: tensor<2x4xf16>, %output: tensor<1x2x64xf16>)
      -> tensor<1x2x64xf16> {
    %fc1w = hip.constant {location = "/weights.bin", offset = 0 : i64,
                          size = 4096 : i64, symbol_name_hint = "fc1w"}
        : tensor<4x64x16xui8>
    %fc1s = hip.constant {location = "/weights.bin", offset = 4096 : i64,
                          size = 1024 : i64, symbol_name_hint = "fc1s"}
        : tensor<4x64x2xf16>
    %fc1b = hip.constant {location = "/weights.bin", offset = 5120 : i64,
                          size = 512 : i64, symbol_name_hint = "fc1b"}
        : tensor<4x64xf16>
    %fc1z = hip.constant {location = "/weights.bin", offset = 5632 : i64,
                          size = 256 : i64, symbol_name_hint = "fc1z"}
        : tensor<4x64x1xui8>
    %fc2w = hip.constant {location = "/weights.bin", offset = 5888 : i64,
                          size = 2048 : i64, symbol_name_hint = "fc2w"}
        : tensor<4x64x8xui8>
    %fc2s = hip.constant {location = "/weights.bin", offset = 7936 : i64,
                          size = 512 : i64, symbol_name_hint = "fc2s"}
        : tensor<4x64x1xf16>
    %fc2b = hip.constant {location = "/weights.bin", offset = 8448 : i64,
                          size = 512 : i64, symbol_name_hint = "fc2b"}
        : tensor<4x64xf16>
    %fc2z = hip.constant {location = "/weights.bin", offset = 8960 : i64,
                          size = 256 : i64, symbol_name_hint = "fc2z"}
        : tensor<4x64x1xui8>
    %result = hip.qmoe(%ctx)
        ins(%input, %router, %fc1w, %fc1s, %fc2w, %fc2s :
            tensor<1x2x64xf16>, tensor<2x4xf16>, tensor<4x64x16xui8>,
            tensor<4x64x2xf16>, tensor<4x64x8xui8>, tensor<4x64x1xf16>)
        fc1_bias(%fc1b : tensor<4x64xf16>)
        fc2_bias(%fc2b : tensor<4x64xf16>)
        fc1_zero_points(%fc1z : tensor<4x64x1xui8>)
        fc2_zero_points(%fc2z : tensor<4x64x1xui8>)
        outs(%output : tensor<1x2x64xf16>)
        {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32,
         activation_type = "swiglu", block_size = 32 : i64,
         expert_weight_bits = 2 : i64, k = 2 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         swiglu_limit = 10.0 : f32, use_sparse_mixer = 0 : i64}
        : tensor<1x2x64xf16>
    return %result : tensor<1x2x64xf16>
  }
}
