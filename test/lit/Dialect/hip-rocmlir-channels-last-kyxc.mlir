// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-rocmlir-channels-last with kyxc: a reader whose conv reads the NHWC
// tensor as its input also takes its constant filter OHWI (KYXC), permuted at
// compile time, and transposes it back to OIHW at the top of its body. The
// producer (NCHW input) keeps its OIHW filter; a filter that is not a constant
// stays OIHW; a constant another conv also reads keeps its OIHW copy for it.
// The second hip-mlir-opt re-verifies the kernels.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor \
// RUN:   --hip-rocmlir-channels-last="min-spatial=16 kyxc=1 accel-types=f16" %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s --check-prefix=KYXC
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor \
// RUN:   --hip-rocmlir-channels-last="min-spatial=16 accel-types=f16" %s \
// RUN:   | FileCheck %s --check-prefix=OIHW

// OIHW-NOT: tensor<16x3x3x16xf16>
// OIHW-NOT: tensor<16x3x3x8xf16>

// Constant filters: only the reader's goes OHWI.

// KYXC-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// KYXC-SAME: tensor<1x8x4x8xf16>, %{{[a-z0-9]+}}: tensor<16x8x3x3xf16>
// KYXC-NOT: hip.transpose({{.*}}) ins(%{{[a-z0-9]+}} : tensor<16x3x3x8xf16>)
// KYXC: return
// KYXC-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// KYXC-SAME: %[[A:[a-z0-9]+]]: tensor<1x4x8x16xf16>, %[[W:[a-z0-9]+]]: tensor<16x3x3x16xf16>
// KYXC-DAG: %[[WB:.*]] = hip.transpose({{.*}}) ins(%[[W]] : tensor<16x3x3x16xf16>) {{.*}}{perm = [0, 3, 1, 2]}
// KYXC-DAG: %[[AB:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<1x4x8x16xf16>) {{.*}}{perm = [0, 3, 1, 2]}
// KYXC: hip.conv({{.*}}) ins(%[[AB]], %[[WB]],
// KYXC-LABEL: func.func @main_graph
// KYXC-NOT: tensor<16x16x3x3xf16>
// KYXC: %[[C:.*]] = hip.constant {source_name = "w1", value = dense<5.000000e-01> : tensor<16x3x3x16xf16>}
// KYXC: hip.rocmlir({{.*}}) @mlir_conv_{{[0-9]+}} ins(%{{.*}}, %[[C]], %{{.*}} :

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>)
    -> tensor<1x16x4x8xf16> {
  %w0 = hip.constant {source_name = "w0", value = dense<0.25> : tensor<16x8x3x3xf16>}
      : tensor<16x8x3x3xf16>
  %b0 = hip.constant {value = dense<0.125> : tensor<16xf16>} : tensor<16xf16>
  %w1 = hip.constant {source_name = "w1", value = dense<0.5> : tensor<16x16x3x3xf16>}
      : tensor<16x16x3x3xf16>
  %b1 = hip.constant {value = dense<0.0625> : tensor<16xf16>} : tensor<16xf16>
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x8x4x8xf16>,
                                          tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x4x8xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x16x4x8xf16>,
                                          tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c1 : tensor<1x16x4x8xf16>
}

// -----

// One constant read by both convs: the NCHW-input producer keeps the OIHW
// constant, the NHWC-input reader gets an OHWI copy.

// KYXC-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// KYXC-SAME: tensor<1x16x4x8xf16>, %{{[a-z0-9]+}}: tensor<16x16x3x3xf16>
// KYXC-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// KYXC-SAME: tensor<1x4x8x16xf16>, %{{[a-z0-9]+}}: tensor<16x3x3x16xf16>
// KYXC-LABEL: func.func @main_graph
// KYXC-DAG: %[[O:.*]] = hip.constant {source_name = "w", value = dense<5.000000e-01> : tensor<16x16x3x3xf16>}
// KYXC-DAG: %[[K:.*]] = hip.constant {source_name = "w", value = dense<5.000000e-01> : tensor<16x3x3x16xf16>}
// KYXC: hip.rocmlir({{.*}}) @mlir_conv_{{[0-9]+}} ins(%{{.*}}, %[[O]] :
// KYXC: hip.rocmlir({{.*}}) @mlir_conv_{{[0-9]+}} ins(%{{.*}}, %[[K]] :

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x16x4x8xf16>)
    -> tensor<1x16x4x8xf16> {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<16x16x3x3xf16>}
      : tensor<16x16x3x3xf16>
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w : tensor<1x16x4x8xf16>, tensor<16x16x3x3xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x4x8xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w : tensor<1x16x4x8xf16>, tensor<16x16x3x3xf16>)
      outs(%e1 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c1 : tensor<1x16x4x8xf16>
}

// -----

// A filter that is not a constant (a graph argument) stays OIHW, though the
// edge is stored NHWC.

// KYXC-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// KYXC-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// KYXC-SAME: tensor<1x4x8x16xf16>, %{{[a-z0-9]+}}: tensor<16x16x3x3xf16>
// KYXC-NOT: tensor<16x3x3x16xf16>
// KYXC-LABEL: func.func @main_graph

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x4x8xf16> {
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x8x4x8xf16>,
                                          tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x4x8xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x16x4x8xf16>,
                                          tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c1 : tensor<1x16x4x8xf16>
}
