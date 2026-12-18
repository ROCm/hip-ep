// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// onnx.HardSwish has no HIP op of its own: it decomposes to
// x * HardSigmoid(x, alpha=1/6, beta=0.5), and the inner HardSigmoid decomposes
// further to Mul/Add/Clip, which lowers to hip.max then hip.min. So a converted
// HardSwish is observable as the HardSigmoid chain followed by one outer
// hip.mul, with no onnx.* op left behind.
//
// The decomposition is emitted from the pre-lowering loop rather than
// convertComputeOps; see HardSwishConversion.cpp for why that distinction
// decides whether the emitted primitives are ever converted.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // MobileNetV3's h-swish block shape, f32.
  func.func @test_hard_swish_f32(%input: tensor<1x16x14x14xf32>)
      -> tensor<1x16x14x14xf32> {
    // CHECK-LABEL: func.func @test_hard_swish_f32
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x16x14x14xf32>)
    %y = "onnx.HardSwish"(%input)
        : (tensor<1x16x14x14xf32>) -> tensor<1x16x14x14xf32>

    // CHECK-NOT: onnx.HardSwish
    // CHECK-NOT: onnx.HardSigmoid
    // CHECK-NOT: onnx.Mul
    // The inner HardSigmoid's alpha = 1/6 (binary32) and beta = 0.5, asserted
    // in emission order so a swapped or dropped attribute fails here.
    // CHECK: hip.constant {{.*}}value = dense<0.166666672> : tensor<f32>
    // CHECK: hip.mul
    // CHECK: hip.constant {{.*}}value = dense<5.000000e-01> : tensor<f32>
    // CHECK: hip.add
    // CHECK: hip.max
    // The clamp's result is captured here, and the outer multiply below must
    // take it as its second operand, not the raw input.
    // CHECK: %[[G:.*]] = hip.min
    // The outer multiply by x, which comes last.
    // CHECK: hip.mul{{.*}}ins(%[[X]], %[[G]] :

    return %y : tensor<1x16x14x14xf32>
  }

  // f16 narrows the alpha constant the same way HardSigmoid does, so the
  // asserted value is the f32 1/6 rounded to half.
  func.func @test_hard_swish_f16(%input: tensor<1x16xf16>) -> tensor<1x16xf16> {
    // CHECK-LABEL: func.func @test_hard_swish_f16
    %y = "onnx.HardSwish"(%input) : (tensor<1x16xf16>) -> tensor<1x16xf16>

    // CHECK-NOT: onnx.HardSwish
    // CHECK-NOT: onnx.HardSigmoid
    // CHECK: hip.constant {{.*}}value = dense<1.666260e-01> : tensor<f16>
    // CHECK: hip.mul
    // CHECK: hip.constant {{.*}}value = dense<5.000000e-01> : tensor<f16>
    // CHECK: hip.add
    // CHECK: hip.max
    // CHECK: hip.min
    // CHECK: hip.mul

    return %y : tensor<1x16xf16>
  }

  // f64 and bf16 are in the ONNX op's type set, but the HardSigmoid it would
  // emit declines them. The HardSwish pattern declines first, so the op stays
  // in place for the pipeline to reject, and no HardSigmoid is emitted in its
  // place. Pinned so the gate is not widened before the runtime support exists.
  func.func @test_hard_swish_f64_unconverted(%input: tensor<2x4xf64>)
      -> tensor<2x4xf64> {
    // CHECK-LABEL: func.func @test_hard_swish_f64_unconverted
    %y = "onnx.HardSwish"(%input) : (tensor<2x4xf64>) -> tensor<2x4xf64>

    // CHECK: onnx.HardSwish
    // CHECK-NOT: onnx.HardSigmoid
    // CHECK-NOT: hip.max

    return %y : tensor<2x4xf64>
  }

  func.func @test_hard_swish_bf16_unconverted(%input: tensor<2x4xbf16>)
      -> tensor<2x4xbf16> {
    // CHECK-LABEL: func.func @test_hard_swish_bf16_unconverted
    %y = "onnx.HardSwish"(%input) : (tensor<2x4xbf16>) -> tensor<2x4xbf16>

    // CHECK: onnx.HardSwish
    // CHECK-NOT: onnx.HardSigmoid
    // CHECK-NOT: hip.max

    return %y : tensor<2x4xbf16>
  }
}
