// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-rocmlir-channels-last with kyxc: a convolution that reads a channels-last
// tensor of the model, through a Transpose the anchor fusion took into the
// kernel, also takes its constant filter OHWI. Nothing else of the kernel or of
// main_graph changes. Every condition of a tensor the pass stores itself holds
// here too: the element type runs on matrix cores, the channels fill whole
// vector loads, height times width is at least min-spatial, the convolution is
// not grouped, one dispatch calls the kernel, and the filter is a constant. A
// 1x1 filter stays: it is the same bytes in both orders.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor \
// RUN:   --hip-rocmlir-channels-last="min-spatial=16 kyxc=1 accel-types=f16,i8" %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s

// The layout off, and KYXC filters off: no filter changes.
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor \
// RUN:   --hip-rocmlir-channels-last="min-spatial=0 kyxc=1 accel-types=f16,i8" %s \
// RUN:   | FileCheck %s --check-prefix=OFF
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor \
// RUN:   --hip-rocmlir-channels-last="min-spatial=16 accel-types=f16,i8" %s \
// RUN:   | FileCheck %s --check-prefix=OFF

// OFF-NOT: tensor<{{[0-9]+}}x3x3x{{[0-9]+}}x{{f16|f32|i8}}>

// The filter goes OHWI, the activation argument stays as the fusion left it.
// CHECK-LABEL: func.func @mlir_transpose_conv_{{[0-9]+}}(
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<1x4x8x16xf16>, %[[W:[a-z0-9]+]]: tensor<8x3x3x16xf16>) -> tensor<1x8x4x8xf16>
// CHECK-DAG: %[[WB:.*]] = hip.transpose({{.*}}) ins(%[[W]] : tensor<8x3x3x16xf16>) {{.*}}{perm = [0, 3, 1, 2]}
// CHECK-DAG: %[[AB:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<1x4x8x16xf16>) {{.*}}{perm = [0, 3, 1, 2]}
// CHECK: hip.conv({{.*}}) ins(%[[AB]], %[[WB]] :
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor<8x16x3x3xf16>
// CHECK: %[[C:.*]] = hip.constant {source_name = "w", value = dense<5.000000e-01> : tensor<8x3x3x16xf16>}
// CHECK: hip.rocmlir({{.*}}) @mlir_transpose_conv_{{[0-9]+}} ins(%arg1, %[[C]] :
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x16xf16>)
    -> tensor<1x8x4x8xf16> {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<8x16x3x3xf16>} : tensor<8x16x3x3xf16>
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x4x8xf16>, tensor<8x16x3x3xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c : tensor<1x8x4x8xf16>
}

// -----

// f32 does not run on matrix cores here: unchanged.
// CHECK-LABEL: func.func @mlir_transpose_conv
// CHECK-SAME: tensor<1x4x8x16xf32>, %{{[a-z0-9]+}}: tensor<8x16x3x3xf32>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x16xf32>)
    -> tensor<1x8x4x8xf32> {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<8x16x3x3xf32>} : tensor<8x16x3x3xf32>
  %e0 = tensor.empty() : tensor<1x16x4x8xf32>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x16xf32>)
      outs(%e0 : tensor<1x16x4x8xf32>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf32>
  %e1 = tensor.empty() : tensor<1x8x4x8xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x4x8xf32>, tensor<8x16x3x3xf32>)
      outs(%e1 : tensor<1x8x4x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf32>
  return %c : tensor<1x8x4x8xf32>
}

// -----

// 12 channels do not fill a vector load: unchanged.
// CHECK-LABEL: func.func @mlir_transpose_conv
// CHECK-SAME: tensor<1x4x8x12xf16>, %{{[a-z0-9]+}}: tensor<8x12x3x3xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x12xf16>)
    -> tensor<1x8x4x8xf16> {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<8x12x3x3xf16>} : tensor<8x12x3x3xf16>
  %e0 = tensor.empty() : tensor<1x12x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x12xf16>)
      outs(%e0 : tensor<1x12x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x12x4x8xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x12x4x8xf16>, tensor<8x12x3x3xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c : tensor<1x8x4x8xf16>
}

// -----

// Below min-spatial: unchanged.
// CHECK-LABEL: func.func @mlir_transpose_conv
// CHECK-SAME: tensor<1x3x5x16xf16>, %{{[a-z0-9]+}}: tensor<8x16x3x3xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x3x5x16xf16>)
    -> tensor<1x8x3x5xf16> {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<8x16x3x3xf16>} : tensor<8x16x3x3xf16>
  %e0 = tensor.empty() : tensor<1x16x3x5xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x3x5x16xf16>)
      outs(%e0 : tensor<1x16x3x5xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x3x5xf16>
  %e1 = tensor.empty() : tensor<1x8x3x5xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x3x5xf16>, tensor<8x16x3x3xf16>)
      outs(%e1 : tensor<1x8x3x5xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x3x5xf16>
  return %c : tensor<1x8x3x5xf16>
}

// -----

// A grouped convolution: unchanged.
// CHECK-LABEL: func.func @mlir_transpose_conv
// CHECK-SAME: tensor<1x4x8x16xf16>, %{{[a-z0-9]+}}: tensor<8x8x3x3xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x16xf16>)
    -> tensor<1x8x4x8xf16> {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<8x8x3x3xf16>} : tensor<8x8x3x3xf16>
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x4x8xf16>, tensor<8x8x3x3xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 2 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c : tensor<1x8x4x8xf16>
}

// -----

// A 1x1 filter is the same bytes in both orders: unchanged.
// CHECK-LABEL: func.func @mlir_transpose_conv
// CHECK-SAME: tensor<1x4x8x16xf16>, %{{[a-z0-9]+}}: tensor<8x16x1x1xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x16xf16>)
    -> tensor<1x8x4x8xf16> {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<8x16x1x1xf16>} : tensor<8x16x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x4x8xf16>, tensor<8x16x1x1xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c : tensor<1x8x4x8xf16>
}

// -----

// A Transpose whose source is not channels-last (width and height swapped
// too): unchanged.
// CHECK-LABEL: func.func @mlir_transpose_conv
// CHECK-SAME: tensor<1x8x4x16xf16>, %{{[a-z0-9]+}}: tensor<8x16x3x3xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x16xf16>)
    -> tensor<1x8x4x8xf16> {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<8x16x3x3xf16>} : tensor<8x16x3x3xf16>
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x8x4x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 2, 1]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x4x8xf16>, tensor<8x16x3x3xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c : tensor<1x8x4x8xf16>
}

// -----

// A filter that is not a constant: unchanged.
// CHECK-LABEL: func.func @mlir_transpose_conv
// CHECK-SAME: tensor<1x4x8x16xf16>, %{{[a-z0-9]+}}: tensor<8x16x3x3xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x16xf16>,
                      %w: tensor<8x16x3x3xf16>)
    -> tensor<1x8x4x8xf16> {
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x4x8xf16>, tensor<8x16x3x3xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c : tensor<1x8x4x8xf16>
}

// -----

// A channels-first input: unchanged.
// CHECK-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// CHECK-SAME: tensor<1x16x4x8xf16>, %{{[a-z0-9]+}}: tensor<8x16x3x3xf16>
// CHECK-LABEL: func.func @main_graph
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x16x4x8xf16>)
    -> tensor<1x8x4x8xf16> {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<8x16x3x3xf16>} : tensor<8x16x3x3xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x16x4x8xf16>, tensor<8x16x3x3xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c : tensor<1x8x4x8xf16>
}

// -----

// One constant for a channels-last and a channels-first input: the second
// convolution keeps the OIHW constant.
// CHECK-DAG: func.func @mlir_transpose_conv_{{[0-9]+}}(%{{[a-z0-9]+}}: tensor<1x4x8x16xf16>, %{{[a-z0-9]+}}: tensor<8x3x3x16xf16>)
// CHECK-DAG: func.func @mlir_conv_{{[0-9]+}}(%{{[a-z0-9]+}}: tensor<1x16x4x8xf16>, %{{[a-z0-9]+}}: tensor<8x16x3x3xf16>)
// CHECK-LABEL: func.func @main_graph
// CHECK-DAG: hip.constant {source_name = "w", value = dense<5.000000e-01> : tensor<8x16x3x3xf16>}
// CHECK-DAG: hip.constant {source_name = "w", value = dense<5.000000e-01> : tensor<8x3x3x16xf16>}
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x16xf16>,
                      %in2: tensor<1x16x4x8xf16>)
    -> (tensor<1x8x4x8xf16>, tensor<1x8x4x8xf16>) {
  %w = hip.constant {source_name = "w", value = dense<0.5> : tensor<8x16x3x3xf16>} : tensor<8x16x3x3xf16>
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x4x8xf16>, tensor<8x16x3x3xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  %e2 = tensor.empty() : tensor<1x8x4x8xf16>
  %d = hip.conv(%ctx) ins(%in2, %w : tensor<1x16x4x8xf16>, tensor<8x16x3x3xf16>)
      outs(%e2 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c, %d : tensor<1x8x4x8xf16>, tensor<1x8x4x8xf16>
}

// -----

// An 8-bit convolution on a target that runs i8 on matrix cores: as f16.
// CHECK-LABEL: func.func @mlir_transpose_quant_conv
// CHECK-SAME: tensor<1x4x8x16xi8>, %{{[a-z0-9]+}}: tensor<16x3x3x16xi8>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x16xi8>)
    -> tensor<1x16x4x8xi8> {
  %s = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %w = hip.constant {value = dense<1> : tensor<16x16x3x3xi8>} : tensor<16x16x3x3xi8>
  %b = hip.constant {value = dense<3> : tensor<16xi32>} : tensor<16xi32>
  %e = tensor.empty() : tensor<1x16x4x8xi8>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x16xi8>)
      outs(%e : tensor<1x16x4x8xi8>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xi8>
  %e0 = tensor.empty() : tensor<1x16x4x8xi8>
  %y0 = hip.qlinear_conv(%ctx) ins(%x, %s, %z, %w, %s, %z, %s, %z, %b :
      tensor<1x16x4x8xi8>, tensor<f32>, tensor<i8>, tensor<16x16x3x3xi8>,
      tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>, tensor<16xi32>)
      outs(%e0 : tensor<1x16x4x8xi8>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xi8>
  return %y0 : tensor<1x16x4x8xi8>
}

// -----

// Two dispatches call the kernel: its signature stays.
// CHECK-LABEL: func.func @shared(
// CHECK-SAME: tensor<1x4x8x16xf16>, %{{[a-z0-9]+}}: tensor<8x16x3x3xf16>
func.func @shared(%x: tensor<1x4x8x16xf16>, %w: tensor<8x16x3x3xf16>)
    -> tensor<1x8x4x8xf16> attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x4x8x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf16>
  %e = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x16x4x8xf16>, tensor<8x16x3x3xf16>)
      outs(%e : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c : tensor<1x8x4x8xf16>
}

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x4x8x16xf16>,
                      %b: tensor<1x4x8x16xf16>)
    -> (tensor<1x8x4x8xf16>, tensor<1x8x4x8xf16>) {
  %w = hip.constant {value = dense<0.5> : tensor<8x16x3x3xf16>} : tensor<8x16x3x3xf16>
  %e0 = tensor.empty() : tensor<1x8x4x8xf16>
  %k0 = hip.rocmlir(%ctx) @shared ins(%a, %w : tensor<1x4x8x16xf16>, tensor<8x16x3x3xf16>)
      outs(%e0 : tensor<1x8x4x8xf16>) : tensor<1x8x4x8xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %k1 = hip.rocmlir(%ctx) @shared ins(%b, %w : tensor<1x4x8x16xf16>, tensor<8x16x3x3xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>) : tensor<1x8x4x8xf16>
  return %k0, %k1 : tensor<1x8x4x8xf16>, tensor<1x8x4x8xf16>
}

// -----

// A Winograd conv behind the Transpose is no rocMLIR kernel: unchanged.
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.constant {{.*}} : tensor<16x16x3x3xf16>
// CHECK: hip.winograd_conv({{.*}}) ins({{.*}} : tensor<1x16x4x8xf16>, tensor<16x16x3x3xf16>, tensor<16xf16>)
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x16xf16>)
    -> tensor<1x16x4x8xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<16x16x3x3xf16>} : tensor<16x16x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<16xf16>} : tensor<16xf16>
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x4x8xf16>
  %c = hip.winograd_conv(%ctx) ins(%x, %w, %b : tensor<1x16x4x8xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%e1 : tensor<1x16x4x8xf16>)
      {activation = "relu", alpha = 0.0 : f64} : tensor<1x16x4x8xf16>
  return %c : tensor<1x16x4x8xf16>
}

// -----

// Distinct filter values: element [o][i][y][x] = 2 * i + x goes to
// [o][y][x][i], so each row holds the 8 channels of one column.
// CHECK-LABEL: func.func @mlir_transpose_conv
// CHECK-SAME: tensor<1x4x8x8xf16>, %{{[a-z0-9]+}}: tensor<1x1x2x8xf16>
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.constant {{.*}}dense<{{\[\[\[\[}}0.000000e+00, 2.000000e+00, 4.000000e+00, 6.000000e+00, 8.000000e+00, 1.000000e+01, 1.200000e+01, 1.400000e+01], [1.000000e+00, 3.000000e+00, 5.000000e+00, 7.000000e+00, 9.000000e+00, 1.100000e+01, 1.300000e+01, 1.500000e+01{{\]\]\]\]}}> : tensor<1x1x2x8xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>)
    -> tensor<1x1x4x8xf16> {
  %w = hip.constant {value = dense<[[[[0.0, 1.0]], [[2.0, 3.0]], [[4.0, 5.0]],
      [[6.0, 7.0]], [[8.0, 9.0]], [[10.0, 11.0]], [[12.0, 13.0]],
      [[14.0, 15.0]]]]> : tensor<1x8x1x2xf16>} : tensor<1x8x1x2xf16>
  %e0 = tensor.empty() : tensor<1x8x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x8xf16>)
      outs(%e0 : tensor<1x8x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x8x4x8xf16>
  %e1 = tensor.empty() : tensor<1x1x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x4x8xf16>, tensor<1x8x1x2xf16>)
      outs(%e1 : tensor<1x1x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 2],
       pads = [0, 0, 0, 1], strides = [1, 1]} : tensor<1x1x4x8xf16>
  return %c : tensor<1x1x4x8xf16>
}

// -----

// A filter held as a memory address is read only with memory-sources (off
// here; RocMlirChannelsLastUnit has the live address): unchanged.
// CHECK-LABEL: func.func @mlir_transpose_conv
// CHECK-SAME: tensor<1x4x8x16xf16>, %{{[a-z0-9]+}}: tensor<8x16x3x3xf16>
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.constant {memory_address = 4096 : i64, size = 2304 : i64} : tensor<8x16x3x3xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x16xf16>)
    -> tensor<1x8x4x8xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 2304 : i64} : tensor<8x16x3x3xf16>
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %x = hip.transpose(%ctx) ins(%in : tensor<1x4x8x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x4x8xf16>, tensor<8x16x3x3xf16>)
      outs(%e1 : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  return %c : tensor<1x8x4x8xf16>
}

// -----

// The kernel uses the filter a second time: unchanged.
// CHECK-LABEL: func.func @twice(
// CHECK-SAME: tensor<1x4x8x16xf16>, %{{[a-z0-9]+}}: tensor<8x16x3x3xf16>
func.func @twice(%x: tensor<1x4x8x16xf16>, %w: tensor<8x16x3x3xf16>)
    -> (tensor<1x8x4x8xf16>, tensor<8x16x3x3xf16>) attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x4x8x16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x8xf16>
  %e = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x16x4x8xf16>, tensor<8x16x3x3xf16>)
      outs(%e : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  %e1 = tensor.empty() : tensor<8x16x3x3xf16>
  %d = hip.add(%ctx) ins(%w, %w : tensor<8x16x3x3xf16>, tensor<8x16x3x3xf16>)
      outs(%e1 : tensor<8x16x3x3xf16>) -> tensor<8x16x3x3xf16>
  return %c, %d : tensor<1x8x4x8xf16>, tensor<8x16x3x3xf16>
}

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x4x8x16xf16>)
    -> (tensor<1x8x4x8xf16>, tensor<8x16x3x3xf16>) {
  %w = hip.constant {value = dense<0.5> : tensor<8x16x3x3xf16>} : tensor<8x16x3x3xf16>
  %e0 = tensor.empty() : tensor<1x8x4x8xf16>
  %e1 = tensor.empty() : tensor<8x16x3x3xf16>
  %k:2 = hip.rocmlir(%ctx) @twice ins(%a, %w : tensor<1x4x8x16xf16>, tensor<8x16x3x3xf16>)
      outs(%e0, %e1 : tensor<1x8x4x8xf16>, tensor<8x16x3x3xf16>)
      : tensor<1x8x4x8xf16>, tensor<8x16x3x3xf16>
  return %k#0, %k#1 : tensor<1x8x4x8xf16>, tensor<8x16x3x3xf16>
}
