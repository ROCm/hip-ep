// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' %t/shared.mlir | FileCheck %s --check-prefix=SHARED
// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' %t/mixed.mlir | FileCheck %s --check-prefix=MIXED

// SHARED: hipdnn.constant_source_kinds = array<i32: 4, 4, 4, 4, 4, 4, 4, 4, 4, 4>
// SHARED-COUNT-10: hip.external_data = {disk_resident
// MIXED: hipdnn.constant_source_kinds = array<i32: 2, 2, 2, 2, 2, 2, 2, 2, 2, 2>
// MIXED-NOT: disk_resident
// MIXED: func.func @two_qmoes

//--- shared.mlir
module {
  func.func @two_qmoes(%ctx: !hip.context, %x: tensor<1x2x32xf16>,
                       %router: tensor<2x2xf16>,
                       %out: tensor<1x2x32xf16>) -> tensor<1x2x32xf16> {
    %w1a = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 1024 : i64} : tensor<2x32x16xui8>
    %s1a = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 256 : i64} : tensor<2x32x2xf16>
    %b1 = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 128 : i64} : tensor<2x32xf16>
    %w2a = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 512 : i64} : tensor<2x32x8xui8>
    %s2a = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 128 : i64} : tensor<2x32x1xf16>
    %b2 = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 128 : i64} : tensor<2x32xf16>
    %w1b = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 1024 : i64} : tensor<2x32x16xui8>
    %s1b = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 256 : i64} : tensor<2x32x2xf16>
    %w2b = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 512 : i64} : tensor<2x32x8xui8>
    %s2b = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 128 : i64} : tensor<2x32x1xf16>
    %a = hip.qmoe(%ctx) ins(%x, %router, %w1a, %s1a, %w2a, %s2a :
        tensor<1x2x32xf16>, tensor<2x2xf16>, tensor<2x32x16xui8>,
        tensor<2x32x2xf16>, tensor<2x32x8xui8>, tensor<2x32x1xf16>)
        fc1_bias(%b1 : tensor<2x32xf16>) fc2_bias(%b2 : tensor<2x32xf16>)
        outs(%out : tensor<1x2x32xf16>)
        {expert_weight_bits = 4 : i64, k = 1 : i64, block_size = 16 : i64,
         normalize_routing_weights = 0 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64, activation_alpha = 1.0 : f32,
         activation_beta = 1.0 : f32, swiglu_limit = 7.0 : f32,
         activation_type = "swiglu"} : tensor<1x2x32xf16>
    %b = hip.qmoe(%ctx) ins(%a, %router, %w1b, %s1b, %w2b, %s2b :
        tensor<1x2x32xf16>, tensor<2x2xf16>, tensor<2x32x16xui8>,
        tensor<2x32x2xf16>, tensor<2x32x8xui8>, tensor<2x32x1xf16>)
        fc1_bias(%b1 : tensor<2x32xf16>) fc2_bias(%b2 : tensor<2x32xf16>)
        outs(%out : tensor<1x2x32xf16>)
        {expert_weight_bits = 4 : i64, k = 1 : i64, block_size = 16 : i64,
         normalize_routing_weights = 0 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64, activation_alpha = 1.0 : f32,
         activation_beta = 1.0 : f32, swiglu_limit = 7.0 : f32,
         activation_type = "swiglu"} : tensor<1x2x32xf16>
    return %b : tensor<1x2x32xf16>
  }
}

//--- mixed.mlir
module {
  func.func @two_qmoes(%ctx: !hip.context, %x: tensor<1x2x32xf16>,
                       %router: tensor<2x2xf16>,
                       %out: tensor<1x2x32xf16>) -> (tensor<1x2x32xf16>, tensor<2x32xf16>) {
    %w1a = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 1024 : i64} : tensor<2x32x16xui8>
    %s1a = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 256 : i64} : tensor<2x32x2xf16>
    %b1 = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 128 : i64} : tensor<2x32xf16>
    %w2a = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 512 : i64} : tensor<2x32x8xui8>
    %s2a = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 128 : i64} : tensor<2x32x1xf16>
    %b2 = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 128 : i64} : tensor<2x32xf16>
    %w1b = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 1024 : i64} : tensor<2x32x16xui8>
    %s1b = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 256 : i64} : tensor<2x32x2xf16>
    %w2b = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 512 : i64} : tensor<2x32x8xui8>
    %s2b = hip.constant {location = "/model/text.onnx.data", offset = 0 : i64, size = 128 : i64} : tensor<2x32x1xf16>
    %a = hip.qmoe(%ctx) ins(%x, %router, %w1a, %s1a, %w2a, %s2a :
        tensor<1x2x32xf16>, tensor<2x2xf16>, tensor<2x32x16xui8>,
        tensor<2x32x2xf16>, tensor<2x32x8xui8>, tensor<2x32x1xf16>)
        fc1_bias(%b1 : tensor<2x32xf16>) fc2_bias(%b2 : tensor<2x32xf16>)
        outs(%out : tensor<1x2x32xf16>)
        {expert_weight_bits = 4 : i64, k = 1 : i64, block_size = 16 : i64,
         normalize_routing_weights = 0 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64, activation_alpha = 1.0 : f32,
         activation_beta = 1.0 : f32, swiglu_limit = 7.0 : f32,
         activation_type = "swiglu"} : tensor<1x2x32xf16>
    %b = hip.qmoe(%ctx) ins(%a, %router, %w1b, %s1b, %w2b, %s2b :
        tensor<1x2x32xf16>, tensor<2x2xf16>, tensor<2x32x16xui8>,
        tensor<2x32x2xf16>, tensor<2x32x8xui8>, tensor<2x32x1xf16>)
        fc1_bias(%b1 : tensor<2x32xf16>) fc2_bias(%b2 : tensor<2x32xf16>)
        outs(%out : tensor<1x2x32xf16>)
        {expert_weight_bits = 4 : i64, k = 1 : i64, block_size = 16 : i64,
         normalize_routing_weights = 0 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64, activation_alpha = 1.0 : f32,
         activation_beta = 1.0 : f32, swiglu_limit = 7.0 : f32,
         activation_type = "swiglu"} : tensor<1x2x32xf16>
    return %b, %b1 : tensor<1x2x32xf16>, tensor<2x32xf16>
  }
}
