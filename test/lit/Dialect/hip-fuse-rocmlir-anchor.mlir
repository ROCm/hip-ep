// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The anchor pass takes the modules of hip-fuse-rocmlir-elementwise whole into
// the anchor kernels. The second hip-mlir-opt re-verifies the outlined kernels.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s

// A prologue module that only the conv reads and an epilogue module that
// keeps the conv's shape both go into the conv kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.kernel}
// CHECK: %[[N:.*]] = hip.neg
// CHECK: %[[C:.*]] = hip.conv({{.*}}) ins(%[[N]],
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins(%[[C]],
// CHECK: %[[M:.*]] = hip.mul({{.*}}) ins(%[[A]], %[[A]] :
// CHECK: return %[[M]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_elementwise
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}}
// CHECK-NOT: hip.neg
// CHECK: return %[[K]]

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %r: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %ne = tensor.empty() : tensor<1x8x4x4xf16>
  %n = hip.neg(%ctx) ins(%in : tensor<1x8x4x4xf16>)
      outs(%ne : tensor<1x8x4x4xf16>) : tensor<1x8x4x4xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%n, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %ae = tensor.empty() : tensor<1x16x4x4xf16>
  %a = hip.add(%ctx) ins(%c, %r : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
      outs(%ae : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  %me = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.mul(%ctx) ins(%a, %a : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
      outs(%me : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %m : tensor<1x16x4x4xf16>
}

// -----

// A lone transpose that reads the matmul is the kernel's epilogue.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: %[[MM:.*]] = hip.matmul
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[MM]] :
// CHECK: return %[[T]]
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} {{.*}} : tensor<8x4xf16>
// CHECK-NOT: hip.transpose
// CHECK: return %[[K]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<4x16xf16>,
                      %y: tensor<16x8xf16>) -> tensor<8x4xf16> {
  %e = tensor.empty() : tensor<4x8xf16>
  %mm = hip.matmul(%ctx) ins(%x, %y : tensor<4x16xf16>, tensor<16x8xf16>)
      outs(%e : tensor<4x8xf16>) : tensor<4x8xf16>
  %te = tensor.empty() : tensor<8x4xf16>
  %t = hip.transpose(%ctx) ins(%mm : tensor<4x8xf16>)
      outs(%te : tensor<8x4xf16>) {perm = [1, 0]} : tensor<8x4xf16>
  return %t : tensor<8x4xf16>
}

// -----

// A transpose that only feeds the next matmul is that kernel's input view, not
// the first kernel's epilogue: the first matmul stores its natural layout and
// the second reads it transposed through its input transform map.

// CHECK-LABEL: func.func @mlir_matmul_{{[0-9]+}}
// CHECK-SAME: -> tensor<4x8xf16>
// CHECK-NOT: hip.transpose
// CHECK-LABEL: func.func @mlir_transpose_matmul_{{[0-9]+}}
// CHECK-SAME: (%{{.*}}: tensor<6x8xf16>, %{{.*}}: tensor<4x8xf16>)
// CHECK: hip.transpose({{.*}}) ins(%{{.*}} : tensor<4x8xf16>)
// CHECK: hip.matmul
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: %[[P:.*]] = hip.rocmlir({{.*}}) @mlir_matmul_{{[0-9]+}} {{.*}} : tensor<4x8xf16>
// CHECK: hip.rocmlir({{.*}}) @mlir_transpose_matmul_{{[0-9]+}} ins({{.*}}, %[[P]] :

func.func @main_graph(%ctx: !hip.context, %x: tensor<4x16xf16>,
                      %y: tensor<16x8xf16>,
                      %a: tensor<6x8xf16>) -> tensor<6x4xf16> {
  %e = tensor.empty() : tensor<4x8xf16>
  %mm = hip.matmul(%ctx) ins(%x, %y : tensor<4x16xf16>, tensor<16x8xf16>)
      outs(%e : tensor<4x8xf16>) : tensor<4x8xf16>
  %te = tensor.empty() : tensor<8x4xf16>
  %t = hip.transpose(%ctx) ins(%mm : tensor<4x8xf16>)
      outs(%te : tensor<8x4xf16>) {perm = [1, 0]} : tensor<8x4xf16>
  %e2 = tensor.empty() : tensor<6x4xf16>
  %mm2 = hip.matmul(%ctx) ins(%a, %t : tensor<6x8xf16>, tensor<8x4xf16>)
      outs(%e2 : tensor<6x4xf16>) : tensor<6x4xf16>
  return %mm2 : tensor<6x4xf16>
}

// -----

// A transpose that another op also reads would keep running, so the producer
// takes it as its epilogue as before.

// CHECK-LABEL: func.func @mlir_matmul_transpose_{{[0-9]+}}
// CHECK: hip.transpose
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose

func.func @main_graph(%ctx: !hip.context, %x: tensor<4x16xf16>,
                      %y: tensor<16x8xf16>,
                      %a: tensor<6x8xf16>) -> (tensor<6x4xf16>, tensor<8x4xf16>) {
  %e = tensor.empty() : tensor<4x8xf16>
  %mm = hip.matmul(%ctx) ins(%x, %y : tensor<4x16xf16>, tensor<16x8xf16>)
      outs(%e : tensor<4x8xf16>) : tensor<4x8xf16>
  %te = tensor.empty() : tensor<8x4xf16>
  %t = hip.transpose(%ctx) ins(%mm : tensor<4x8xf16>)
      outs(%te : tensor<8x4xf16>) {perm = [1, 0]} : tensor<8x4xf16>
  %e2 = tensor.empty() : tensor<6x4xf16>
  %mm2 = hip.matmul(%ctx) ins(%a, %t : tensor<6x8xf16>, tensor<8x4xf16>)
      outs(%e2 : tensor<6x4xf16>) : tensor<6x4xf16>
  return %mm2, %t : tensor<6x4xf16>, tensor<8x4xf16>
}

// -----

// A module with no anchor that saves a launch becomes an elementwise kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.kernel, rock.nongemm}
// CHECK: %[[A:.*]] = hip.add
// CHECK: %[[M:.*]] = hip.mul({{.*}}) ins(%[[A]], %[[A]] :
// CHECK: return %[[M]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.add
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}}
// CHECK: return %[[K]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<4x16xf16>,
                      %y: tensor<4x16xf16>) -> tensor<4x16xf16> {
  %ae = tensor.empty() : tensor<4x16xf16>
  %a = hip.add(%ctx) ins(%x, %y : tensor<4x16xf16>, tensor<4x16xf16>)
      outs(%ae : tensor<4x16xf16>) -> tensor<4x16xf16>
  %me = tensor.empty() : tensor<4x16xf16>
  %m = hip.mul(%ctx) ins(%a, %a : tensor<4x16xf16>, tensor<4x16xf16>)
      outs(%me : tensor<4x16xf16>) -> tensor<4x16xf16>
  return %m : tensor<4x16xf16>
}

// -----

// An epilogue module that broadcasts the conv result to a larger shape stays
// outside the conv kernel and becomes an elementwise kernel of its own.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.kernel, rock.nongemm}
// CHECK: %[[A:.*]] = hip.add
// CHECK: %[[M:.*]] = hip.mul({{.*}}) ins(%[[A]], %[[A]] :
// CHECK: return %[[M]]
// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: %[[C:.*]] = hip.conv
// CHECK-NEXT: return %[[C]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_elementwise
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}}
// CHECK: %[[E:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins(%[[K]],
// CHECK: return %[[E]]

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %z: tensor<2x16x4x4xf16>) -> tensor<2x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %ae = tensor.empty() : tensor<2x16x4x4xf16>
  %a = hip.add(%ctx) ins(%c, %z : tensor<1x16x4x4xf16>, tensor<2x16x4x4xf16>)
      outs(%ae : tensor<2x16x4x4xf16>) -> tensor<2x16x4x4xf16>
  %me = tensor.empty() : tensor<2x16x4x4xf16>
  %m = hip.mul(%ctx) ins(%a, %a : tensor<2x16x4x4xf16>, tensor<2x16x4x4xf16>)
      outs(%me : tensor<2x16x4x4xf16>) -> tensor<2x16x4x4xf16>
  return %m : tensor<2x16x4x4xf16>
}

// -----

// A module with two inputs is a prologue too: the 1x1 conv kernel loads both
// inputs and computes the add and the max on the fly.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.kernel}
// CHECK: %[[A:.*]] = hip.add
// CHECK: %[[MX:.*]] = hip.max({{.*}}) ins(%[[A]],
// CHECK: hip.conv({{.*}}) ins(%[[MX]],
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.add
// CHECK: hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins(%arg1, %arg2, %arg3, %arg4 :
// CHECK-NOT: hip.rocmlir

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %r: tensor<1x8x4x4xf16>, %w: tensor<16x8x1x1xf16>,
                      %b: tensor<16xf16>) -> tensor<1x16x4x4xf16> {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  %ae = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.add(%ctx) ins(%x, %r : tensor<1x8x4x4xf16>, tensor<1x8x4x4xf16>)
      outs(%ae : tensor<1x8x4x4xf16>) -> tensor<1x8x4x4xf16>
  %me = tensor.empty() : tensor<1x8x4x4xf16>
  %m = hip.max(%ctx) ins(%a, %zero : tensor<1x8x4x4xf16>, tensor<f16>)
      outs(%me : tensor<1x8x4x4xf16>) : tensor<1x8x4x4xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%m, %w, %b : tensor<1x8x4x4xf16>,
                                      tensor<16x8x1x1xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// A 3x3 conv loads each input element nine times, so the two-input module
// stays its own kernel and computes the add and the max once.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: rock.nongemm
// CHECK: hip.add
// CHECK: hip.max
// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.kernel}
// CHECK-NOT: hip.add
// CHECK: hip.conv
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[M:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins(%arg1, %arg2 :
// CHECK: hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins(%[[M]], %arg3, %arg4 :

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %r: tensor<1x8x4x4xf16>, %w: tensor<16x8x3x3xf16>,
                      %b: tensor<16xf16>) -> tensor<1x16x4x4xf16> {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  %ae = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.add(%ctx) ins(%x, %r : tensor<1x8x4x4xf16>, tensor<1x8x4x4xf16>)
      outs(%ae : tensor<1x8x4x4xf16>) -> tensor<1x8x4x4xf16>
  %me = tensor.empty() : tensor<1x8x4x4xf16>
  %m = hip.max(%ctx) ins(%a, %zero : tensor<1x8x4x4xf16>, tensor<f16>)
      outs(%me : tensor<1x8x4x4xf16>) : tensor<1x8x4x4xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%m, %w, %b : tensor<1x8x4x4xf16>,
                                      tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// A reshape without an init leads to a transpose: both are the epilogue.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: %[[MM:.*]] = hip.matmul
// CHECK: %[[V:.*]] = tensor.expand_shape %[[MM]]
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[V]] :
// CHECK: return %[[T]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.expand_shape
// CHECK-NOT: hip.transpose

func.func @main_graph(%ctx: !hip.context, %x: tensor<4x16xf16>,
                      %y: tensor<16x8xf16>) -> tensor<2x4x4xf16> {
  %e = tensor.empty() : tensor<4x8xf16>
  %mm = hip.matmul(%ctx) ins(%x, %y : tensor<4x16xf16>, tensor<16x8xf16>)
      outs(%e : tensor<4x8xf16>) : tensor<4x8xf16>
  %v = tensor.expand_shape %mm [[0], [1, 2]] output_shape [4, 2, 4]
      : tensor<4x8xf16> into tensor<4x2x4xf16>
  %te = tensor.empty() : tensor<2x4x4xf16>
  %t = hip.transpose(%ctx) ins(%v : tensor<4x2x4xf16>)
      outs(%te : tensor<2x4x4xf16>) {perm = [1, 0, 2]} : tensor<2x4x4xf16>
  return %t : tensor<2x4x4xf16>
}

// -----

// A reshape without an init leads to a module: both are the epilogue.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[CC:.*]] = tensor.collapse_shape %[[C]]
// CHECK: %[[RC:.*]] = tensor.collapse_shape %arg3
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins(%[[RC]], %[[CC]] :
// CHECK: return %[[A]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.add
// CHECK-NOT: tensor.collapse_shape

func.func @main_graph(%ctx: !hip.context, %r: tensor<1x16x4x4xf16>,
                      %in: tensor<1x8x4x4xf16>, %w: tensor<16x8x3x3xf16>,
                      %b: tensor<16xf16>) -> tensor<1x16x16xf16> {
  %rc = tensor.collapse_shape %r [[0], [1], [2, 3]]
      : tensor<1x16x4x4xf16> into tensor<1x16x16xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %cc = tensor.collapse_shape %c [[0], [1], [2, 3]]
      : tensor<1x16x4x4xf16> into tensor<1x16x16xf16>
  %ae = tensor.empty() : tensor<1x16x16xf16>
  %a = hip.add(%ctx) ins(%rc, %cc : tensor<1x16x16xf16>, tensor<1x16x16xf16>)
      outs(%ae : tensor<1x16x16xf16>) -> tensor<1x16x16xf16>
  return %a : tensor<1x16x16xf16>
}

// -----

// A crop that only reads the epilogue module, through a reshape, joins the
// kernel after it (a decomposed ConvTranspose drops its border this way), so
// the kernel stores the cropped value and the concat reads it directly.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: %[[C:.*]] = hip.conv
// CHECK: hip.leaky_relu
// CHECK: %[[V:.*]] = tensor.collapse_shape
// CHECK: %[[S:.*]] = tensor.extract_slice %[[V]][0, 0, 1] [1, 8, 30] [1, 1, 1]
// CHECK: return %[[S]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} {{.*}} : tensor<1x8x30xf16>
// CHECK: tensor.insert_slice %[[K]]

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w: tensor<8x8x3x3xf16>, %b: tensor<8xf16>,
                      %r: tensor<1x8x4x8xf16>, %skip: tensor<1x8x30xf16>)
    -> tensor<1x16x30xf16> {
  %e = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x8xf16>,
                                       tensor<8x8x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  %ae = tensor.empty() : tensor<1x8x4x8xf16>
  %a = hip.add(%ctx) ins(%c, %r : tensor<1x8x4x8xf16>, tensor<1x8x4x8xf16>)
      outs(%ae : tensor<1x8x4x8xf16>) -> tensor<1x8x4x8xf16>
  %le = tensor.empty() : tensor<1x8x4x8xf16>
  %l = hip.leaky_relu(%ctx) ins(%a : tensor<1x8x4x8xf16>)
      outs(%le : tensor<1x8x4x8xf16>) : tensor<1x8x4x8xf16>
  %v = tensor.collapse_shape %l [[0], [1], [2, 3]]
      : tensor<1x8x4x8xf16> into tensor<1x8x32xf16>
  %s = tensor.extract_slice %v[0, 0, 1] [1, 8, 30] [1, 1, 1]
      : tensor<1x8x32xf16> to tensor<1x8x30xf16>
  %cat = tensor.empty() : tensor<1x16x30xf16>
  %i0 = tensor.insert_slice %s into %cat[0, 0, 0] [1, 8, 30] [1, 1, 1]
      : tensor<1x8x30xf16> into tensor<1x16x30xf16>
  %i1 = tensor.insert_slice %skip into %i0[0, 8, 0] [1, 8, 30] [1, 1, 1]
      : tensor<1x8x30xf16> into tensor<1x16x30xf16>
  return %i1 : tensor<1x16x30xf16>
}

// -----

// The value under the crop has another reader, so the kernel stores it whole
// and the crop stays outside: taking it would store both.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-NOT: tensor.extract_slice
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} {{.*}} : tensor<1x8x4x8xf16>
// CHECK: tensor.extract_slice %[[K]][0, 0, 1, 1] [1, 8, 2, 6] [1, 1, 1, 1]

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w: tensor<8x8x3x3xf16>, %b: tensor<8xf16>,
                      %r: tensor<1x8x4x8xf16>)
    -> (tensor<1x8x2x6xf16>, tensor<1x8x4x8xf16>) {
  %e = tensor.empty() : tensor<1x8x4x8xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x8xf16>,
                                       tensor<8x8x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x4x8xf16>
  %ae = tensor.empty() : tensor<1x8x4x8xf16>
  %a = hip.add(%ctx) ins(%c, %r : tensor<1x8x4x8xf16>, tensor<1x8x4x8xf16>)
      outs(%ae : tensor<1x8x4x8xf16>) -> tensor<1x8x4x8xf16>
  %le = tensor.empty() : tensor<1x8x4x8xf16>
  %l = hip.leaky_relu(%ctx) ins(%a : tensor<1x8x4x8xf16>)
      outs(%le : tensor<1x8x4x8xf16>) : tensor<1x8x4x8xf16>
  %s = tensor.extract_slice %l[0, 0, 1, 1] [1, 8, 2, 6] [1, 1, 1, 1]
      : tensor<1x8x4x8xf16> to tensor<1x8x2x6xf16>
  return %s, %l : tensor<1x8x2x6xf16>, tensor<1x8x4x8xf16>
}

// -----

// A 1x1 conv with 8192 output channels reloads its input about 64 times, so a
// dequantize prologue would convert each input element 64 times: the module
// stays outside the kernel and converts once.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.kernel}
// CHECK-NOT: hip.dequantize_linear
// CHECK: hip.conv
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[D:.*]] = hip.dequantize_linear
// CHECK: hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins(%[[D]],

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xui16>,
                      %w: tensor<8192x8x1x1xf32>, %b: tensor<8192xf32>)
    -> tensor<1x8192x4x4xf32> {
  %s = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %de = tensor.empty() : tensor<1x8x4x4xf32>
  %d = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<1x8x4x4xui16>,
                                                tensor<f32>)
      zero_point(%z : tensor<ui16>) outs(%de : tensor<1x8x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x8x4x4xf32>
  %e = tensor.empty() : tensor<1x8192x4x4xf32>
  %c = hip.conv(%ctx) ins(%d, %w, %b : tensor<1x8x4x4xf32>,
                                      tensor<8192x8x1x1xf32>, tensor<8192xf32>)
      outs(%e : tensor<1x8192x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x8192x4x4xf32>
  return %c : tensor<1x8192x4x4xf32>
}

// -----

// With 16 output channels the conv loads its input once, so the same
// dequantize runs as the conv's prologue.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.kernel}
// CHECK: %[[D:.*]] = hip.dequantize_linear
// CHECK: hip.conv({{.*}}) ins(%[[D]],
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.dequantize_linear
// CHECK: hip.rocmlir

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xui16>,
                      %w: tensor<16x8x1x1xf32>, %b: tensor<16xf32>)
    -> tensor<1x16x4x4xf32> {
  %s = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %de = tensor.empty() : tensor<1x8x4x4xf32>
  %d = hip.dequantize_linear(%ctx) ins(%x, %s : tensor<1x8x4x4xui16>,
                                                tensor<f32>)
      zero_point(%z : tensor<ui16>) outs(%de : tensor<1x8x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x8x4x4xf32>
  %e = tensor.empty() : tensor<1x16x4x4xf32>
  %c = hip.conv(%ctx) ins(%d, %w, %b : tensor<1x8x4x4xf32>,
                                      tensor<16x8x1x1xf32>, tensor<16xf32>)
      outs(%e : tensor<1x16x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf32>
  return %c : tensor<1x16x4x4xf32>
}

// -----

// HipToTosa cannot lower a packed_int4 quantize, so it stays a HIP op after
// the conv kernel instead of joining its epilogue.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.kernel}
// CHECK-NOT: hip.quantize_linear
// CHECK: hip.conv
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}}
// CHECK: hip.quantize_linear({{.*}}) ins(%[[K]],
// CHECK-SAME: packed_int4

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf32>,
                      %w: tensor<16x8x1x1xf32>, %b: tensor<16xf32>)
    -> tensor<1x16x4x4xi8> {
  %s = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %e = tensor.empty() : tensor<1x16x4x4xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf32>,
                                      tensor<16x8x1x1xf32>, tensor<16xf32>)
      outs(%e : tensor<1x16x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf32>
  %qe = tensor.empty() : tensor<1x16x4x4xi8>
  %q = hip.quantize_linear(%ctx) ins(%c, %s : tensor<1x16x4x4xf32>,
                                              tensor<f32>)
      zero_point(%z : tensor<i8>) outs(%qe : tensor<1x16x4x4xi8>)
      {axis = 1 : i64, block_size = 0 : i64, packed_int4, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x16x4x4xi8>
  return %q : tensor<1x16x4x4xi8>
}

// -----

// A matmul with 32 output columns and a 2048-deep reduction relies on
// split-K, which rocMLIR drops for a quantize epilogue. The quantize stays a
// HIP op after the kernel.

// CHECK-LABEL: func.func @mlir_matmul_{{[0-9]+}}
// CHECK-NOT: hip.quantize_linear
// CHECK: hip.matmul
// CHECK-NOT: hip.quantize_linear
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_matmul_{{[0-9]+}}
// CHECK: hip.quantize_linear({{.*}}) ins(%[[K]],

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x2048xf32>,
                      %b: tensor<2048x32xf32>) -> tensor<1x32xi8> {
  %s = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %e = tensor.empty() : tensor<1x32xf32>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<1x2048xf32>, tensor<2048x32xf32>)
      outs(%e : tensor<1x32xf32>) : tensor<1x32xf32>
  %qe = tensor.empty() : tensor<1x32xi8>
  %q = hip.quantize_linear(%ctx) ins(%m, %s : tensor<1x32xf32>, tensor<f32>)
      zero_point(%z : tensor<i8>) outs(%qe : tensor<1x32xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x32xi8>
  return %q : tensor<1x32xi8>
}

// -----

// The same matmul with a 64-deep reduction does not need split-K, so the
// quantize joins its epilogue.

// CHECK-LABEL: func.func @mlir_matmul_quantize_linear_{{[0-9]+}}
// CHECK: hip.matmul
// CHECK: hip.quantize_linear
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK-NOT: hip.quantize_linear

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x64xf32>,
                      %b: tensor<64x32xf32>) -> tensor<1x32xi8> {
  %s = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %e = tensor.empty() : tensor<1x32xf32>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<1x64xf32>, tensor<64x32xf32>)
      outs(%e : tensor<1x32xf32>) : tensor<1x32xf32>
  %qe = tensor.empty() : tensor<1x32xi8>
  %q = hip.quantize_linear(%ctx) ins(%m, %s : tensor<1x32xf32>, tensor<f32>)
      zero_point(%z : tensor<i8>) outs(%qe : tensor<1x32xi8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x32xi8>
  return %q : tensor<1x32xi8>
}

// -----

// An add is linear, so split-K keeps it: the narrow, deep matmul still takes
// its bias add.

// CHECK-LABEL: func.func @mlir_matmul_add_{{[0-9]+}}
// CHECK: hip.matmul
// CHECK: hip.add
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK-NOT: hip.add

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x2048xf32>,
                      %b: tensor<2048x32xf32>, %bias: tensor<1x32xf32>)
    -> tensor<1x32xf32> {
  %e = tensor.empty() : tensor<1x32xf32>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<1x2048xf32>, tensor<2048x32xf32>)
      outs(%e : tensor<1x32xf32>) : tensor<1x32xf32>
  %ae = tensor.empty() : tensor<1x32xf32>
  %r = hip.add(%ctx) ins(%m, %bias : tensor<1x32xf32>, tensor<1x32xf32>)
      outs(%ae : tensor<1x32xf32>) -> tensor<1x32xf32>
  return %r : tensor<1x32xf32>
}

// -----

// At the split-K limits (64 columns, 16 * 64 = 1024 deep) the matmul relies on
// split-K. A relu (max with 0) is not linear in the accumulator, so applied to
// each partial sum it would be wrong: it stays a HIP op after the kernel.

// CHECK-LABEL: func.func @mlir_matmul_{{[0-9]+}}
// CHECK-NOT: hip.max
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_matmul_{{[0-9]+}}
// CHECK: hip.max({{.*}}) ins(%[[K]],

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x1024xf32>,
                      %b: tensor<1024x64xf32>) -> tensor<1x64xf32> {
  %e = tensor.empty() : tensor<1x64xf32>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<1x1024xf32>, tensor<1024x64xf32>)
      outs(%e : tensor<1x64xf32>) : tensor<1x64xf32>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %re = tensor.empty() : tensor<1x64xf32>
  %r = hip.max(%ctx) ins(%m, %zero : tensor<1x64xf32>, tensor<f32>)
      outs(%re : tensor<1x64xf32>) : tensor<1x64xf32>
  return %r : tensor<1x64xf32>
}

// -----

// With 65 columns the matmul does not rely on split-K, so the relu joins its
// epilogue.

// CHECK-LABEL: func.func @mlir_matmul_max_{{[0-9]+}}
// CHECK: hip.matmul
// CHECK: hip.max
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK-NOT: hip.max

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x2048xf32>,
                      %b: tensor<2048x65xf32>) -> tensor<1x65xf32> {
  %e = tensor.empty() : tensor<1x65xf32>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<1x2048xf32>, tensor<2048x65xf32>)
      outs(%e : tensor<1x65xf32>) : tensor<1x65xf32>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %re = tensor.empty() : tensor<1x65xf32>
  %r = hip.max(%ctx) ins(%m, %zero : tensor<1x65xf32>, tensor<f32>)
      outs(%re : tensor<1x65xf32>) : tensor<1x65xf32>
  return %r : tensor<1x65xf32>
}

// -----

// A residual add is linear: rocMLIR divides the residual by the split count,
// so the sum of the splits adds it once. The split-K matmul takes it.

// CHECK-LABEL: func.func @mlir_matmul_add_{{[0-9]+}}
// CHECK: hip.matmul
// CHECK: hip.add
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK-NOT: hip.add

func.func @main_graph(%ctx: !hip.context, %a: tensor<4x2048xf32>,
                      %b: tensor<2048x32xf32>, %residual: tensor<4x32xf32>)
    -> tensor<4x32xf32> {
  %e = tensor.empty() : tensor<4x32xf32>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<4x2048xf32>, tensor<2048x32xf32>)
      outs(%e : tensor<4x32xf32>) : tensor<4x32xf32>
  %ae = tensor.empty() : tensor<4x32xf32>
  %r = hip.add(%ctx) ins(%residual, %m : tensor<4x32xf32>, tensor<4x32xf32>)
      outs(%ae : tensor<4x32xf32>) -> tensor<4x32xf32>
  return %r : tensor<4x32xf32>
}

// -----

// A transpose that feeds a slice with SSA offsets, and the slice feeds the next
// matmul. The slice reads its offsets as kernel arguments, which the kernel
// cannot take, so the slice stays outside. The transpose is then not the
// kernel's input view either: the producer keeps it as its epilogue.

// CHECK-LABEL: func.func @mlir_matmul_transpose_{{[0-9]+}}
// CHECK: hip.transpose
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: tensor.extract_slice
// CHECK: hip.rocmlir

func.func @main_graph(%ctx: !hip.context, %x: tensor<4x16xf16>,
                      %y: tensor<16x8xf16>, %a: tensor<6x4xf16>)
    -> tensor<6x4xf16> {
  %c0 = arith.constant 0 : index
  %e = tensor.empty() : tensor<4x8xf16>
  %mm = hip.matmul(%ctx) ins(%x, %y : tensor<4x16xf16>, tensor<16x8xf16>)
      outs(%e : tensor<4x8xf16>) : tensor<4x8xf16>
  %te = tensor.empty() : tensor<8x4xf16>
  %t = hip.transpose(%ctx) ins(%mm : tensor<4x8xf16>)
      outs(%te : tensor<8x4xf16>) {perm = [1, 0]} : tensor<8x4xf16>
  %s = tensor.extract_slice %t[%c0, %c0] [4, 4] [1, 1]
      : tensor<8x4xf16> to tensor<4x4xf16>
  %e2 = tensor.empty() : tensor<6x4xf16>
  %mm2 = hip.matmul(%ctx) ins(%a, %s : tensor<6x4xf16>, tensor<4x4xf16>)
      outs(%e2 : tensor<6x4xf16>) : tensor<6x4xf16>
  return %mm2 : tensor<6x4xf16>
}

// -----

// A swish is an epilogue of a conv or a gemm, the same as a silu. The kernel
// keeps hip.swish until convert-hip-to-tosa lowers it inside the kernel, so the
// swish is absent from main_graph and present in the kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: hip.conv(
// CHECK: hip.swish(
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.swish
// CHECK: hip.rocmlir(
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %se = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.swish(%ctx) ins(%c : tensor<1x16x4x4xf16>)
      outs(%se : tensor<1x16x4x4xf16>) {alpha = 1.702 : f64} : tensor<1x16x4x4xf16>
  return %s : tensor<1x16x4x4xf16>
}

// -----

// A swish straight after a gemm.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: hip.gemm(
// CHECK: hip.swish(
// CHECK-SAME: alpha = 1.702
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.swish
// CHECK: hip.rocmlir(
func.func @main_graph(%ctx: !hip.context, %x: tensor<770x512xf16>,
                      %w: tensor<512x2048xf16>, %b: tensor<2048xf16>,
                      %w2: tensor<2048x512xf16>, %b2: tensor<512xf16>)
    -> tensor<770x512xf16> {
  %e = tensor.empty() : tensor<770x2048xf16>
  %g = hip.gemm(%ctx) ins(%x, %w, %b : tensor<770x512xf16>,
                                       tensor<512x2048xf16>, tensor<2048xf16>)
      outs(%e : tensor<770x2048xf16>) : tensor<770x2048xf16>
  %se = tensor.empty() : tensor<770x2048xf16>
  %s = hip.swish(%ctx) ins(%g : tensor<770x2048xf16>)
      outs(%se : tensor<770x2048xf16>) {alpha = 1.702 : f64}
      : tensor<770x2048xf16>
  %ge = tensor.empty() : tensor<770x512xf16>
  %g2 = hip.gemm(%ctx) ins(%s, %w2, %b2 : tensor<770x2048xf16>,
                                          tensor<2048x512xf16>, tensor<512xf16>)
      outs(%ge : tensor<770x512xf16>) : tensor<770x512xf16>
  return %g2 : tensor<770x512xf16>
}

// -----

// The swish sits between a reshape of the gemm result and a reshape back, as
// a transformer MLP over a [batch, sequence, hidden] tensor lowers. The views
// move into the kernel with it.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: hip.gemm(
// CHECK: hip.swish(
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.swish
// CHECK: hip.rocmlir(
func.func @main_graph(%ctx: !hip.context, %x: tensor<770x512xf16>,
                      %w: tensor<512x2048xf16>, %b: tensor<2048xf16>,
                      %w2: tensor<2048x512xf16>, %b2: tensor<512xf16>)
    -> tensor<770x512xf16> {
  %e = tensor.empty() : tensor<770x2048xf16>
  %g = hip.gemm(%ctx) ins(%x, %w, %b : tensor<770x512xf16>,
                                       tensor<512x2048xf16>, tensor<2048xf16>)
      outs(%e : tensor<770x2048xf16>) : tensor<770x2048xf16>
  %v = tensor.expand_shape %g [[0, 1], [2]] output_shape [10, 77, 2048]
      : tensor<770x2048xf16> into tensor<10x77x2048xf16>
  %se = tensor.empty() : tensor<10x77x2048xf16>
  %s = hip.swish(%ctx) ins(%v : tensor<10x77x2048xf16>)
      outs(%se : tensor<10x77x2048xf16>) {alpha = 1.702 : f64}
      : tensor<10x77x2048xf16>
  %c = tensor.collapse_shape %s [[0, 1], [2]]
      : tensor<10x77x2048xf16> into tensor<770x2048xf16>
  %ge = tensor.empty() : tensor<770x512xf16>
  %g2 = hip.gemm(%ctx) ins(%c, %w2, %b2 : tensor<770x2048xf16>,
                                          tensor<2048x512xf16>, tensor<512xf16>)
      outs(%ge : tensor<770x512xf16>) : tensor<770x512xf16>
  return %g2 : tensor<770x512xf16>
}

// -----

// A depthwise conv does not take the NHWC to NCHW transpose of its input: the
// folded kernel would read each channel with a stride. The transpose stays a
// kernel of its own.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-NOT: hip.transpose
// CHECK: hip.conv(
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[T:.*]] = hip.transpose(
// CHECK: hip.rocmlir({{.*}} ins(%[[T]],
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x32x32x8xf32>,
                      %w: tensor<8x1x7x7xf32>, %b: tensor<8xf32>)
    -> tensor<1x8x32x32xf32> {
  %te = tensor.empty() : tensor<1x8x32x32xf32>
  %t = hip.transpose(%ctx) ins(%in : tensor<1x32x32x8xf32>)
      outs(%te : tensor<1x8x32x32xf32>) {perm = [0, 3, 1, 2]}
      : tensor<1x8x32x32xf32>
  %e = tensor.empty() : tensor<1x8x32x32xf32>
  %c = hip.conv(%ctx) ins(%t, %w, %b : tensor<1x8x32x32xf32>,
                                       tensor<8x1x7x7xf32>, tensor<8xf32>)
      outs(%e : tensor<1x8x32x32xf32>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x8x32x32xf32>
  return %c : tensor<1x8x32x32xf32>
}

// -----

// The same transpose folds into a conv with one group.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: %[[T:.*]] = hip.transpose(
// CHECK: hip.conv({{.*}}) ins(%[[T]],
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: hip.rocmlir(
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x32x32x8xf32>,
                      %w: tensor<8x8x7x7xf32>, %b: tensor<8xf32>)
    -> tensor<1x8x32x32xf32> {
  %te = tensor.empty() : tensor<1x8x32x32xf32>
  %t = hip.transpose(%ctx) ins(%in : tensor<1x32x32x8xf32>)
      outs(%te : tensor<1x8x32x32xf32>) {perm = [0, 3, 1, 2]}
      : tensor<1x8x32x32xf32>
  %e = tensor.empty() : tensor<1x8x32x32xf32>
  %c = hip.conv(%ctx) ins(%t, %w, %b : tensor<1x8x32x32xf32>,
                                       tensor<8x8x7x7xf32>, tensor<8xf32>)
      outs(%e : tensor<1x8x32x32xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x8x32x32xf32>
  return %c : tensor<1x8x32x32xf32>
}

// -----

// A pointwise producer still fuses into a depthwise conv.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: %[[N:.*]] = hip.neg
// CHECK: hip.conv({{.*}}) ins(%[[N]],
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.neg
// CHECK: hip.rocmlir(
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf32>,
                      %w: tensor<8x1x7x7xf32>, %b: tensor<8xf32>)
    -> tensor<1x8x32x32xf32> {
  %ne = tensor.empty() : tensor<1x8x32x32xf32>
  %n = hip.neg(%ctx) ins(%in : tensor<1x8x32x32xf32>)
      outs(%ne : tensor<1x8x32x32xf32>) : tensor<1x8x32x32xf32>
  %e = tensor.empty() : tensor<1x8x32x32xf32>
  %c = hip.conv(%ctx) ins(%n, %w, %b : tensor<1x8x32x32xf32>,
                                       tensor<8x1x7x7xf32>, tensor<8xf32>)
      outs(%e : tensor<1x8x32x32xf32>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x8x32x32xf32>
  return %c : tensor<1x8x32x32xf32>
}

// -----

// A transpose that leaves the channels in place still folds into a depthwise
// conv.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: %[[T:.*]] = hip.transpose(
// CHECK: hip.conv({{.*}}) ins(%[[T]],
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: hip.rocmlir(
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x16x32xf32>,
                      %w: tensor<8x1x7x7xf32>, %b: tensor<8xf32>)
    -> tensor<1x8x32x16xf32> {
  %te = tensor.empty() : tensor<1x8x32x16xf32>
  %t = hip.transpose(%ctx) ins(%in : tensor<1x8x16x32xf32>)
      outs(%te : tensor<1x8x32x16xf32>) {perm = [0, 1, 3, 2]}
      : tensor<1x8x32x16xf32>
  %e = tensor.empty() : tensor<1x8x32x16xf32>
  %c = hip.conv(%ctx) ins(%t, %w, %b : tensor<1x8x32x16xf32>,
                                       tensor<8x1x7x7xf32>, tensor<8xf32>)
      outs(%e : tensor<1x8x32x16xf32>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x8x32x16xf32>
  return %c : tensor<1x8x32x16xf32>
}
