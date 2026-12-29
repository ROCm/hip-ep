// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --onnx-to-hip-pipeline="winograd=true" \
// RUN:     --dump-pass-pipeline -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PIPE
// RUN: hip-mlir-opt %s --onnx-to-hip-pipeline \
// RUN:     --dump-pass-pipeline -o /dev/null 2>&1 \
// RUN:   | FileCheck %s --check-prefix=PIPE-OFF \
// RUN:       --implicit-check-not=hip-default-winograd-conv
// RUN: hip-mlir-opt %s --onnx-to-hip-pipeline="winograd=true" \
// RUN:     --mlir-print-ir-before=hip-externalize-constants 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ON
// RUN: hip-mlir-opt %s --onnx-to-hip-pipeline \
// RUN:     --mlir-print-ir-before=hip-externalize-constants 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OFF --implicit-check-not=hip.winograd_conv
// RUN: hip-mlir-opt %s --onnx-to-hip-pipeline="winograd=true" \
// RUN:   | FileCheck %s --check-prefix=POOL
// RUN: hip-mlir-opt %s --onnx-to-hip-pipeline="winograd=true" --hip-to-llvm-pipeline \
// RUN:   | FileCheck %s --check-prefix=LLVM

// The default flow's Winograd (OnnxToHipPipelineOptions::winograd, set by
// HIPDNN_EP_WINOGRAD=1): hip-default-winograd-conv runs in the ONNX-to-HIP tail after
// hip-fold-batchnorm, which rewrites conv filters, and before
// hip-externalize-constants, since it takes only a hip.constant filter. It
// runs with the default flow's gate and assigns each op's configuration.
// Without the option the pipeline has no hip-default-winograd-conv.

// PIPE: hip-fold-batchnorm
// PIPE: hip-default-winograd-conv{{\{.*}}gate=default
// PIPE: hip-externalize-constants

// PIPE-OFF: hip-fold-batchnorm
// PIPE-OFF: hip-externalize-constants

// ON-LABEL: IR Dump Before ExternalizeConstantsPass
// ON: hip.winograd_conv(
// ON-DAG: fold_at_end = true
// ON-DAG: input_guard_bytes = 16 : i64
// ON-DAG: shape_class = true
// ON-DAG: waves = 4 : i64

// OFF-LABEL: IR Dump Before ExternalizeConstantsPass
// OFF: hip.conv(

// The function argument has no guard space. Only its pooled copy is safe
// for the Winograd launch.
// POOL: %[[POOL:.*]] = hip.get_pool
// POOL: %[[COPY:.*]] = memref.view %[[POOL]]{{.*}} to memref<1x16x8x8xf16>
// POOL: memref.copy %{{.*}}, %[[COPY]]
// POOL: hip.winograd_conv(%{{.*}}) ins(%[[COPY]],
// LLVM: llvm.call @hipdnn_ep_get_pool_base
// LLVM: llvm.call @wrap_winograd_conv
module {
  func.func @main_graph(%x: tensor<1x16x8x8xf16>) -> tensor<1x16x8x8xf16> {
    %weights = "onnx.Constant"() {value = dense<0.5> : tensor<16x16x3x3xf16>}
        : () -> tensor<16x16x3x3xf16>
    %bias = "onnx.Constant"() {value = dense<1.0> : tensor<16xf16>}
        : () -> tensor<16xf16>
    %conv = "onnx.Conv"(%x, %weights, %bias) {auto_pad = "NOTSET",
        group = 1 : si64, kernel_shape = [3, 3], pads = [1, 1, 1, 1],
        strides = [1, 1]}
        : (tensor<1x16x8x8xf16>, tensor<16x16x3x3xf16>, tensor<16xf16>)
        -> tensor<1x16x8x8xf16>
    return %conv : tensor<1x16x8x8xf16>
  }
}
