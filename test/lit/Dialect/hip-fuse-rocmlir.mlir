// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The second hip-mlir-opt re-parses and re-verifies the outlined kernels. The
// pass runs on func.func but writes new funcs into the parent module, so the
// nested pass manager never re-verifies the module itself; without this pipe a
// kernel that reads a value from main_graph would go unnoticed here and only
// fail later, in whichever module-level pass happens to run next.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor %s \
// RUN:   | hip-mlir-opt --split-input-file \
// RUN:   | FileCheck %s

// A bare `tensor.empty` init is cloned into the kernel, as it always was.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[IN:.*]]: tensor<1x8x4x4xf16>, %[[W:.*]]: tensor<16x8x3x3xf16>, %[[B:.*]]: tensor<16xf16>)
// CHECK: %[[CTX:.*]] = ub.poison : !hip.context
// CHECK: %[[E:.*]] = tensor.empty() : tensor<1x16x4x4xf16>
// CHECK: %[[C:.*]] = hip.conv(%[[CTX]]) ins(%[[IN]], %[[W]], %[[B]] :
// CHECK-SAME: outs(%[[E]] : tensor<1x16x4x4xf16>)
// CHECK: return %[[C]]

// CHECK-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  // CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1x16x4x4xf16>
  // CHECK: hip.rocmlir(%{{.*}}) @mlir_{{[a-z0-9_]+}} ins({{.*}} : tensor<1x8x4x4xf16>, tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%[[EMPTY]] : tensor<1x16x4x4xf16>)
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// A 1-D convolution has no rocMLIR anchor, so convert-onnx-to-hip widens it to
// 2-D by wrapping the operands *and the init* in `tensor.expand_shape`. The
// init's producer is then a reshape that reads a `tensor.empty` of its own, so
// cloning only the reshape would leave the kernel pointing at a value in
// main_graph -- which func.func, being IsolatedFromAbove, rejects. Both ops
// have to travel, and the empty has to be cloned before the reshape that
// reads it. The operand reshapes are absorbed too, so the kernel reads the
// rank-3 tensors as main_graph holds them.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[IN:.*]]: tensor<1x8x4xf16>, %[[W:.*]]: tensor<16x8x3xf16>, %[[B:.*]]: tensor<16xf16>)
// CHECK: %[[CTX:.*]] = ub.poison : !hip.context
// CHECK-DAG: %[[IN4:.*]] = tensor.expand_shape %[[IN]]
// CHECK-DAG: %[[W4:.*]] = tensor.expand_shape %[[W]]
// CHECK-DAG: %[[E:.*]] = tensor.empty() : tensor<1x16x4xf16>
// CHECK-DAG: %[[X:.*]] = tensor.expand_shape %[[E]]
// CHECK: %[[C:.*]] = hip.conv(%[[CTX]]) ins(%[[IN4]], %[[W4]], %[[B]] :
// CHECK-SAME: outs(%[[X]] : tensor<1x16x1x4xf16>)
// CHECK: return %[[C]]

// CHECK-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4xf16>,
                      %w: tensor<16x8x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4xf16> {
  %in4 = tensor.expand_shape %in [[0], [1], [2, 3]]
      output_shape [1, 8, 1, 4] : tensor<1x8x4xf16> into tensor<1x8x1x4xf16>
  %w4 = tensor.expand_shape %w [[0], [1], [2, 3]]
      output_shape [16, 8, 1, 3] : tensor<16x8x3xf16> into tensor<16x8x1x3xf16>
  %e = tensor.empty() : tensor<1x16x4xf16>
  %e4 = tensor.expand_shape %e [[0], [1], [2, 3]]
      output_shape [1, 16, 1, 4] : tensor<1x16x4xf16> into tensor<1x16x1x4xf16>
  %c = hip.conv(%ctx) ins(%in4, %w4, %b : tensor<1x8x1x4xf16>,
                                          tensor<16x8x1x3xf16>, tensor<16xf16>)
      outs(%e4 : tensor<1x16x1x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 3],
       pads = [0, 1, 0, 1], strides = [1, 1]} : tensor<1x16x1x4xf16>
  %out = tensor.collapse_shape %c [[0], [1], [2, 3]]
      : tensor<1x16x1x4xf16> into tensor<1x16x4xf16>
  return %out : tensor<1x16x4xf16>
}

// -----

// An init that is a block argument has no producer to clone at all, so it goes
// straight to the argument list.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[IN:.*]]: tensor<1x8x4x4xf16>, %[[W:.*]]: tensor<16x8x3x3xf16>, %[[B:.*]]: tensor<16xf16>, %[[KBUF:.*]]: tensor<1x16x4x4xf16>)
// CHECK: %[[CTX:.*]] = ub.poison : !hip.context
// CHECK: %[[C:.*]] = hip.conv(%[[CTX]]) ins(%[[IN]], %[[W]], %[[B]] :
// CHECK-SAME: outs(%[[KBUF]] : tensor<1x16x4x4xf16>)

// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: %[[BUF:[a-z0-9_]+]]: tensor<1x16x4x4xf16>) ->
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %buf: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  // CHECK: hip.rocmlir(%{{.*}}) @mlir_{{[a-z0-9_]+}} ins({{.*}}, %[[BUF]] : tensor<1x8x4x4xf16>, tensor<16x8x3x3xf16>, tensor<16xf16>, tensor<1x16x4x4xf16>) outs(%[[BUF]] : tensor<1x16x4x4xf16>)
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%buf : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// When the value an init is built from cannot be rematerialized inside the
// kernel -- here a caller-supplied buffer rather than a fresh `tensor.empty` --
// it is passed in as an extra argument instead. The destination still reaches
// the kernel, and the buffer keeps the identity the caller gave it.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[IN:.*]]: tensor<1x8x4xf16>, %[[W:.*]]: tensor<16x8x3xf16>, %[[B:.*]]: tensor<16xf16>, %[[KBUF:.*]]: tensor<1x16x4xf16>)
// CHECK: %[[CTX:.*]] = ub.poison : !hip.context
// CHECK-NOT: tensor.empty
// CHECK-DAG: %[[IN4:.*]] = tensor.expand_shape %[[IN]]
// CHECK-DAG: %[[W4:.*]] = tensor.expand_shape %[[W]]
// CHECK-DAG: %[[X:.*]] = tensor.expand_shape %[[KBUF]]
// CHECK: %[[C:.*]] = hip.conv(%[[CTX]]) ins(%[[IN4]], %[[W4]], %[[B]] :
// CHECK-SAME: outs(%[[X]] : tensor<1x16x1x4xf16>)

// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: %[[BUF:[a-z0-9_]+]]: tensor<1x16x4xf16>) ->
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4xf16>,
                      %w: tensor<16x8x3xf16>, %b: tensor<16xf16>,
                      %buf: tensor<1x16x4xf16>) -> tensor<1x16x4xf16> {
  %in4 = tensor.expand_shape %in [[0], [1], [2, 3]]
      output_shape [1, 8, 1, 4] : tensor<1x8x4xf16> into tensor<1x8x1x4xf16>
  %w4 = tensor.expand_shape %w [[0], [1], [2, 3]]
      output_shape [16, 8, 1, 3] : tensor<16x8x3xf16> into tensor<16x8x1x3xf16>
  %e4 = tensor.expand_shape %buf [[0], [1], [2, 3]]
      output_shape [1, 16, 1, 4] : tensor<1x16x4xf16> into tensor<1x16x1x4xf16>
  // The buffer is handed to the kernel alongside the data operands.
  // CHECK: hip.rocmlir(%{{.*}}) @mlir_{{[a-z0-9_]+}} ins({{.*}}, %[[BUF]] : tensor<1x8x4xf16>, tensor<16x8x3xf16>, tensor<16xf16>, tensor<1x16x4xf16>)
  %c = hip.conv(%ctx) ins(%in4, %w4, %b : tensor<1x8x1x4xf16>,
                                          tensor<16x8x1x3xf16>, tensor<16xf16>)
      outs(%e4 : tensor<1x16x1x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 3],
       pads = [0, 1, 0, 1], strides = [1, 1]} : tensor<1x16x1x4xf16>
  %out = tensor.collapse_shape %c [[0], [1], [2, 3]]
      : tensor<1x16x1x4xf16> into tensor<1x16x4xf16>
  return %out : tensor<1x16x4xf16>
}

// -----

// A rank-0 operand cannot be a kernel argument: rocMLIR turns each argument
// into a `rock.transforms_to_ptr`, which needs a coordinate to linearize, and
// a scalar has none. The Relu zero is an inline `hip.constant`, so it is
// cloned into the kernel and lowers to a `tosa.const` there.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[IN:.*]]: tensor<1x8x4x4xf16>, %[[W:.*]]: tensor<16x8x3x3xf16>, %[[B:.*]]: tensor<16xf16>)
// CHECK: %[[ZERO:.*]] = hip.constant
// CHECK-SAME: value = dense<0.000000e+00> : tensor<f16>
// CHECK: hip.max
// CHECK-SAME: %[[ZERO]]

// CHECK-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %maxInit = tensor.empty() : tensor<1x16x4x4xf16>
  // The scalar does not appear in the dispatch operand list.
  // CHECK: hip.rocmlir
  // CHECK-SAME: tensor<1x8x4x4xf16>, tensor<16x8x3x3xf16>, tensor<16xf16>) outs
  %r = hip.max(%ctx) ins(%c, %zero : tensor<1x16x4x4xf16>, tensor<f16>)
      outs(%maxInit : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  return %r : tensor<1x16x4x4xf16>
}

// -----

// The same applies to any pointwise op, not just the min/max pair Relu and
// Clip lower to. A residual block scales its sum by a splat before adding it
// back, which reaches the pass as `hip.mul` against a rank-0 constant.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[IN:.*]]: tensor<1x8x4x4xf16>, %[[W:.*]]: tensor<16x8x3x3xf16>, %[[B:.*]]: tensor<16xf16>)
// CHECK: %[[SCALE:.*]] = hip.constant
// CHECK-SAME: value = dense<1.999510e-01> : tensor<f16>
// CHECK: hip.mul
// CHECK-SAME: %[[SCALE]]

// CHECK-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %scale = hip.constant {value = dense<1.999510e-01> : tensor<f16>} : tensor<f16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %mulInit = tensor.empty() : tensor<1x16x4x4xf16>
  // CHECK: hip.rocmlir
  // CHECK-SAME: tensor<1x8x4x4xf16>, tensor<16x8x3x3xf16>, tensor<16xf16>) outs
  %r = hip.mul(%ctx) ins(%c, %scale : tensor<1x16x4x4xf16>, tensor<f16>)
      outs(%mulInit : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %r : tensor<1x16x4x4xf16>
}

// -----

// Only inline constants are cloned. A bound the caller supplies at runtime has
// no value to rematerialize, so it stays a kernel argument -- but crosses the
// boundary as tensor<1xT>. A rank-0 argument reaches rock.transforms_to_ptr
// with no coordinate to linearize; tensor<1xT> carries the single index 0.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: tensor<16xf16>, %[[KBOUND:.*]]: tensor<1xf16>)
// CHECK: hip.max
// CHECK-SAME: %[[KBOUND]]

// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: %[[BOUND:.[a-z0-9_]+]]: tensor<f16>) ->
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %bound: tensor<f16>) -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %maxInit = tensor.empty() : tensor<1x16x4x4xf16>
  // The graph keeps its rank-0 value; only what crosses into the kernel is
  // reshaped.
  // CHECK: %[[R1:.*]] = tensor.reshape %[[BOUND]]
  // CHECK-SAME: (tensor<f16>, tensor<1xindex>) -> tensor<1xf16>
  // CHECK: hip.rocmlir
  // CHECK-SAME: %[[R1]] : tensor<1x8x4x4xf16>, tensor<16x8x3x3xf16>, tensor<16xf16>, tensor<1xf16>) outs
  %r = hip.max(%ctx) ins(%c, %bound : tensor<1x16x4x4xf16>, tensor<f16>)
      outs(%maxInit : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  return %r : tensor<1x16x4x4xf16>
}

// -----

// A runtime scalar that an elementwise module reads crosses the boundary as
// tensor<1xT> too. The module's rank-0 block argument goes away when the
// module is inlined into the kernel, and the mul broadcasts the tensor<1xT>.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: %[[KS:[a-z0-9_]+]]: tensor<1xf16>) -> tensor<1x16x4x4xf16>
// CHECK: hip.mul({{.*}}) ins(%{{.*}}, %[[KS]] : tensor<1x16x4x4xf16>, tensor<1xf16>)
// CHECK: hip.sigmoid

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[RS:.*]] = tensor.reshape
// CHECK-SAME: (tensor<f16>, tensor<1xindex>) -> tensor<1xf16>
// CHECK: hip.rocmlir
// CHECK-SAME: %[[RS]] : {{.*}}tensor<1xf16>) outs
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %s: tensor<f16>) -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %me = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.mul(%ctx) ins(%c, %s : tensor<1x16x4x4xf16>, tensor<f16>)
      outs(%me : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  %se = tensor.empty() : tensor<1x16x4x4xf16>
  %r = hip.sigmoid(%ctx) ins(%m : tensor<1x16x4x4xf16>)
      outs(%se : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  return %r : tensor<1x16x4x4xf16>
}

// -----

// A runtime quantize scale crosses as tensor<1xf32>, which the quantize takes
// as its per-tensor scale.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: %[[KS:[a-z0-9_]+]]: tensor<1xf32>) -> tensor<1x16x4x4xi8>
// CHECK: hip.quantize_linear({{.*}}) ins(%{{.*}}, %[[KS]] : tensor<1x16x4x4xf32>, tensor<1xf32>)

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK-SAME: tensor<1xf32>) outs
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf32>,
                      %w: tensor<16x8x3x3xf32>, %b: tensor<16xf32>,
                      %s: tensor<f32>) -> tensor<1x16x4x4xi8> {
  %e = tensor.empty() : tensor<1x16x4x4xf32>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf32>,
                                        tensor<16x8x3x3xf32>, tensor<16xf32>)
      outs(%e : tensor<1x16x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf32>
  %z = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %qe = tensor.empty() : tensor<1x16x4x4xi8>
  %q = hip.quantize_linear(%ctx) ins(%c, %s : tensor<1x16x4x4xf32>, tensor<f32>)
         zero_point(%z : tensor<i8>) outs(%qe : tensor<1x16x4x4xi8>)
         {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
          saturate = 1 : i64} : tensor<1x16x4x4xi8>
  return %q : tensor<1x16x4x4xi8>
}

// -----

// ONNX BOOL is ui8 outside the kernel. A ui8 value used specifically as a
// Where condition becomes signless i8 in the private rocMLIR kernel ABI, so
// its byte storage can feed rocMLIR arithmetic without a conversion op.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: {{.*}}tensor<1x2x4x3xf32>{{.*}}tensor<1x1x3x5xf32>{{.*}}tensor<1x1x4x5xi8>
// CHECK: hip.where
// CHECK-SAME: tensor<1x1x4x5xi8>

// CHECK-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %a: tensor<1x2x4x3xf32>,
                      %b: tensor<1x1x3x5xf32>,
                      %cond: tensor<1x1x4x5xui8>,
                      %x: tensor<f32>) -> tensor<1x2x4x5xf32> {
  %matmulInit = tensor.empty() : tensor<1x2x4x5xf32>
  %matmul = hip.matmul(%ctx) ins(%a, %b :
      tensor<1x2x4x3xf32>, tensor<1x1x3x5xf32>)
      outs(%matmulInit : tensor<1x2x4x5xf32>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<1x2x4x5xf32>
  %whereInit = tensor.empty() : tensor<1x2x4x5xf32>
  // CHECK: hip.rocmlir
  // CHECK-SAME: %{{.*}} : tensor<1x2x4x3xf32>, tensor<1x1x3x5xf32>, tensor<1x1x4x5xui8>, tensor<1xf32>)
  %result = hip.where(%ctx) ins(%cond, %x, %matmul :
      tensor<1x1x4x5xui8>, tensor<f32>, tensor<1x2x4x5xf32>)
      outs(%whereInit : tensor<1x2x4x5xf32>) : tensor<1x2x4x5xf32>
  return %result : tensor<1x2x4x5xf32>
}

// -----

// An NHWC convolution arrives wrapped in layout transposes, and the graph
// around it transposes back for the residual add. Every transpose becomes part
// of the kernel's input or output layout, so the kernel reads the NHWC
// activation and filter directly and main_graph keeps no hip.transpose. Each
// absorbed view's input takes the argument slot of the value it replaced.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[X:[a-z0-9]+]]: tensor<1x4x4x8xf16>, %[[W:[a-z0-9]+]]: tensor<16x3x3x8xf16>, %{{[a-z0-9]+}}: tensor<16xf16>, %[[R:[a-z0-9]+]]: tensor<1x16x4x4xf16>) -> tensor<1x4x4x16xf16>
// CHECK-DAG: hip.transpose({{.*}}) ins(%[[X]] : tensor<1x4x4x8xf16>)
// CHECK-DAG: hip.transpose({{.*}}) ins(%[[W]] : tensor<16x3x3x8xf16>)
// CHECK: hip.conv
// CHECK: hip.transpose
// CHECK: hip.add
// CHECK-SAME: %[[R]]
// CHECK: %[[OUT:.*]] = hip.transpose
// CHECK: return %[[OUT]]

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: hip.rocmlir
// CHECK-NOT: hip.transpose
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x4x8xf16>,
                      %w: tensor<16x3x3x8xf16>, %b: tensor<16xf16>,
                      %r: tensor<1x16x4x4xf16>) -> tensor<1x4x4x16xf16> {
  %xe = tensor.empty() : tensor<1x8x4x4xf16>
  %xn = hip.transpose(%ctx) ins(%x : tensor<1x4x4x8xf16>)
      outs(%xe : tensor<1x8x4x4xf16>) {perm = [0, 3, 1, 2]} : tensor<1x8x4x4xf16>
  %we = tensor.empty() : tensor<16x8x3x3xf16>
  %wn = hip.transpose(%ctx) ins(%w : tensor<16x3x3x8xf16>)
      outs(%we : tensor<16x8x3x3xf16>) {perm = [0, 3, 1, 2]} : tensor<16x8x3x3xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%xn, %wn, %b : tensor<1x8x4x4xf16>,
                                         tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %ce = tensor.empty() : tensor<1x4x4x16xf16>
  %cl = hip.transpose(%ctx) ins(%c : tensor<1x16x4x4xf16>)
      outs(%ce : tensor<1x4x4x16xf16>) {perm = [0, 2, 3, 1]} : tensor<1x4x4x16xf16>
  %te = tensor.empty() : tensor<1x16x4x4xf16>
  %t = hip.transpose(%ctx) ins(%cl : tensor<1x4x4x16xf16>)
      outs(%te : tensor<1x16x4x4xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x4xf16>
  %ae = tensor.empty() : tensor<1x16x4x4xf16>
  %a = hip.add(%ctx) ins(%t, %r : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
      outs(%ae : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  %oe = tensor.empty() : tensor<1x4x4x16xf16>
  %o = hip.transpose(%ctx) ins(%a : tensor<1x16x4x4xf16>)
      outs(%oe : tensor<1x4x4x16xf16>) {perm = [0, 2, 3, 1]} : tensor<1x4x4x16xf16>
  return %o : tensor<1x4x4x16xf16>
}

// -----

// A unary op on the activation is a prologue of the kernel when nothing else
// reads it: the kernel takes the f32 tensor and casts as it loads.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[X:[a-z0-9]+]]: tensor<1x4x4x8xf32>,
// CHECK: hip.cast({{.*}}) ins(%[[X]] : tensor<1x4x4x8xf32>)
// CHECK: hip.transpose
// CHECK: hip.conv

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.cast
// CHECK-NOT: hip.transpose
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x4x8xf32>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %he = tensor.empty() : tensor<1x4x4x8xf16>
  %h = hip.cast(%ctx) ins(%x : tensor<1x4x4x8xf32>)
      outs(%he : tensor<1x4x4x8xf16>) {to = 10 : i64} : tensor<1x4x4x8xf16>
  %xe = tensor.empty() : tensor<1x8x4x4xf16>
  %xn = hip.transpose(%ctx) ins(%h : tensor<1x4x4x8xf16>)
      outs(%xe : tensor<1x8x4x4xf16>) {perm = [0, 3, 1, 2]} : tensor<1x8x4x4xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%xn, %w, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// rocMLIR cannot load an i64 tensor, so a cast from i64 stays outside and the
// kernel takes its f32 result.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%{{[a-z0-9]+}}: tensor<4x8xf32>, %{{[a-z0-9]+}}: tensor<8x16xf32>)
// CHECK-NOT: hip.cast
// CHECK: hip.matmul

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[CAST:.*]] = hip.cast({{.*}}) ins(%{{.*}} : tensor<4x8xi64>)
// CHECK: hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins(%[[CAST]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi64>,
                      %w: tensor<8x16xf32>) -> tensor<4x16xf32> {
  %fe = tensor.empty() : tensor<4x8xf32>
  %f = hip.cast(%ctx) ins(%x : tensor<4x8xi64>)
      outs(%fe : tensor<4x8xf32>) {to = 1 : i64} : tensor<4x8xf32>
  %e = tensor.empty() : tensor<4x16xf32>
  %m = hip.matmul(%ctx) ins(%f, %w : tensor<4x8xf32>, tensor<8x16xf32>)
      outs(%e : tensor<4x16xf32>) : tensor<4x16xf32>
  return %m : tensor<4x16xf32>
}

// -----

// Nor can it store one: a cast to i64 ends the forward chain.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<4x16xf32>
// CHECK-NOT: hip.cast

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K:.*]] = hip.rocmlir
// CHECK: hip.cast({{.*}}) ins(%[[K]] : tensor<4x16xf32>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xf32>,
                      %w: tensor<8x16xf32>) -> tensor<4x16xi64> {
  %e = tensor.empty() : tensor<4x16xf32>
  %m = hip.matmul(%ctx) ins(%x, %w : tensor<4x8xf32>, tensor<8x16xf32>)
      outs(%e : tensor<4x16xf32>) : tensor<4x16xf32>
  %ie = tensor.empty() : tensor<4x16xi64>
  %i = hip.cast(%ctx) ins(%m : tensor<4x16xf32>)
      outs(%ie : tensor<4x16xi64>) {to = 7 : i64} : tensor<4x16xi64>
  return %i : tensor<4x16xi64>
}

// -----

// An anchor that reads an i64 tensor itself does not become a kernel.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: hip.matmul
func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xi64>,
                      %w: tensor<8x16xi64>) -> tensor<4x16xi64> {
  %e = tensor.empty() : tensor<4x16xi64>
  %m = hip.matmul(%ctx) ins(%x, %w : tensor<4x8xi64>, tensor<8x16xi64>)
      outs(%e : tensor<4x16xi64>) : tensor<4x16xi64>
  return %m : tensor<4x16xi64>
}

// -----

// A transpose with a reader outside the kernel would keep running for that
// reader, so absorbing it saves nothing. It stays outside the conv kernel, and
// with the cast that feeds it becomes an elementwise kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.kernel, rock.nongemm}
// CHECK: %[[CAST:.*]] = hip.cast
// CHECK: hip.transpose({{.*}}) ins(%[[CAST]]
// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%{{[a-z0-9]+}}: tensor<1x8x4x4xf16>,
// CHECK-NOT: hip.cast
// CHECK-NOT: hip.transpose
// CHECK: hip.conv

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[T:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}}
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins(%[[T]], {{.*}} :
// CHECK: return %[[K]], %[[T]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x4x8xf32>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> (tensor<1x16x4x4xf16>, tensor<1x8x4x4xf16>) {
  %he = tensor.empty() : tensor<1x4x4x8xf16>
  %h = hip.cast(%ctx) ins(%x : tensor<1x4x4x8xf32>)
      outs(%he : tensor<1x4x4x8xf16>) {to = 10 : i64} : tensor<1x4x4x8xf16>
  %xe = tensor.empty() : tensor<1x8x4x4xf16>
  %xn = hip.transpose(%ctx) ins(%h : tensor<1x4x4x8xf16>)
      outs(%xe : tensor<1x8x4x4xf16>) {perm = [0, 3, 1, 2]} : tensor<1x8x4x4xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%xn, %w, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c, %xn : tensor<1x16x4x4xf16>, tensor<1x8x4x4xf16>
}

// -----

// The filter never takes a pointwise prologue: the cast would rerun in every
// workgroup that loads the filter. It stays a separate op.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: tensor<16x8x3x3xf16>
// CHECK-NOT: hip.cast

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.cast
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf32>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %we = tensor.empty() : tensor<16x8x3x3xf16>
  %wh = hip.cast(%ctx) ins(%w : tensor<16x8x3x3xf32>)
      outs(%we : tensor<16x8x3x3xf16>) {to = 10 : i64} : tensor<16x8x3x3xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %wh, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// A matmul takes the transposes on both sides, as a convolution does: the
// kernel reads the untransposed A and writes the transposed result.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[A:.*]]: tensor<16x8xf16>, %{{.*}}: tensor<16x32xf16>) -> tensor<32x8xf16>
// CHECK: %[[AT:.*]] = hip.transpose({{.*}}) ins(%[[A]]
// CHECK: %[[M:.*]] = hip.matmul({{.*}}) ins(%[[AT]],
// CHECK: %[[O:.*]] = hip.transpose({{.*}}) ins(%[[M]]
// CHECK: return %[[O]]

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: hip.rocmlir
// CHECK-NOT: hip.transpose
func.func @main_graph(%ctx: !hip.context, %a: tensor<16x8xf16>,
                      %b: tensor<16x32xf16>) -> tensor<32x8xf16> {
  %ae = tensor.empty() : tensor<8x16xf16>
  %at = hip.transpose(%ctx) ins(%a : tensor<16x8xf16>)
      outs(%ae : tensor<8x16xf16>) {perm = [1, 0]} : tensor<8x16xf16>
  %e = tensor.empty() : tensor<8x32xf16>
  %m = hip.matmul(%ctx) ins(%at, %b : tensor<8x16xf16>, tensor<16x32xf16>)
      outs(%e : tensor<8x32xf16>) : tensor<8x32xf16>
  %oe = tensor.empty() : tensor<32x8xf16>
  %o = hip.transpose(%ctx) ins(%m : tensor<8x32xf16>)
      outs(%oe : tensor<32x8xf16>) {perm = [1, 0]} : tensor<32x8xf16>
  return %o : tensor<32x8xf16>
}

// -----

// A pointwise op that broadcasts the anchor result ends the chain: rocMLIR
// cannot map the wider output back to the GEMM tile.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x32xf16>
// CHECK: hip.matmul
// CHECK-NOT: hip.add
// CHECK: return

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K:.*]] = hip.rocmlir
// CHECK: hip.add({{.*}}) ins(%{{.*}}, %[[K]] : tensor<2x32xf16>, tensor<1x32xf16>)
func.func @main_graph(%ctx: !hip.context, %a: tensor<1x16xf16>,
                      %b: tensor<16x32xf16>, %r: tensor<2x32xf16>)
    -> tensor<2x32xf16> {
  %e = tensor.empty() : tensor<1x32xf16>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<1x16xf16>, tensor<16x32xf16>)
      outs(%e : tensor<1x32xf16>) : tensor<1x32xf16>
  %ae = tensor.empty() : tensor<2x32xf16>
  %s = hip.add(%ctx) ins(%r, %m : tensor<2x32xf16>, tensor<1x32xf16>)
      outs(%ae : tensor<2x32xf16>) -> tensor<2x32xf16>
  return %s : tensor<2x32xf16>
}

// -----

// A group split folded back into channels is a reshape on the activation. The
// kernel reads the grouped tensor and collapses it as it loads.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[XG:[a-z0-9]+]]: tensor<1x2x4x4x4xf16>,
// CHECK: tensor.collapse_shape %[[XG]]
// CHECK: hip.conv

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.collapse_shape
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %xg: tensor<1x2x4x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %x = tensor.collapse_shape %xg [[0], [1, 2], [3], [4]]
      : tensor<1x2x4x4x4xf16> into tensor<1x8x4x4xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// A Split into a conv is a unit-stride channel slice of the activation. The
// kernel takes the whole tensor and reads only its half.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[XW:[a-z0-9]+]]: tensor<1x16x4x4xf16>,
// CHECK: tensor.extract_slice %[[XW]][0, 8, 0, 0] [1, 8, 4, 4] [1, 1, 1, 1]
// CHECK: hip.conv

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %xw: tensor<1x16x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %x = tensor.extract_slice %xw[0, 8, 0, 0] [1, 8, 4, 4] [1, 1, 1, 1]
      : tensor<1x16x4x4xf16> to tensor<1x8x4x4xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// HipToTosa has no lowering for a strided slice, so it stays in main_graph.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%{{[a-z0-9]+}}: tensor<1x8x4x4xf16>,
// CHECK-NOT: tensor.extract_slice

// CHECK-LABEL: func.func @main_graph
// CHECK: tensor.extract_slice
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %xw: tensor<1x16x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %x = tensor.extract_slice %xw[0, 0, 0, 0] [1, 8, 4, 4] [1, 2, 1, 1]
      : tensor<1x16x4x4xf16> to tensor<1x8x4x4xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// A filter stored flat is reshaped in the kernel. Views are free on the
// filter, unlike a pointwise prologue.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%{{[a-z0-9]+}}: tensor<1x8x4x4xf16>, %[[WF:[a-z0-9]+]]: tensor<16x72xf16>,
// CHECK: tensor.expand_shape %[[WF]]
// CHECK: hip.conv

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.expand_shape
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %wf: tensor<16x72xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %w = tensor.expand_shape %wf [[0], [1, 2, 3]] output_shape [16, 8, 3, 3]
      : tensor<16x72xf16> into tensor<16x8x3x3xf16>
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// A per-channel epilogue operand broadcast by hip.expand is read in its
// compact form. The constant target shape is cloned with the expand, so it is
// not a kernel argument.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: tensor<16xf16>, %[[S:[a-z0-9]+]]: tensor<1x16x1x1xf16>) -> tensor<1x16x4x4xf16>
// CHECK-DAG: %[[SHAPE:.*]] = arith.constant dense<[1, 16, 4, 4]> : tensor<4xi64>
// CHECK-DAG: hip.conv
// CHECK: %[[SB:.*]] = hip.expand({{.*}}) ins(%[[S]], %[[SHAPE]]
// CHECK: hip.mul({{.*}}) ins(%{{.*}}, %[[SB]]

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.expand
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %s: tensor<1x16x1x1xf16>) -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %shape = arith.constant dense<[1, 16, 4, 4]> : tensor<4xi64>
  %se = tensor.empty() : tensor<1x16x4x4xf16>
  %sb = hip.expand(%ctx) ins(%s, %shape : tensor<1x16x1x1xf16>, tensor<4xi64>)
      outs(%se : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  %me = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.mul(%ctx) ins(%c, %sb : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
      outs(%me : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %m : tensor<1x16x4x4xf16>
}

// -----

// A target shape computed at run time cannot be cloned into the kernel, so the
// broadcast stays in main_graph and the kernel reads its full result.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: tensor<16xf16>, %{{[a-z0-9]+}}: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
// CHECK-NOT: hip.expand

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.expand
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %s: tensor<1x16x1x1xf16>, %shape: tensor<4xi64>)
    -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %se = tensor.empty() : tensor<1x16x4x4xf16>
  %sb = hip.expand(%ctx) ins(%s, %shape : tensor<1x16x1x1xf16>, tensor<4xi64>)
      outs(%se : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  %me = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.mul(%ctx) ins(%c, %sb : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
      outs(%me : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %m : tensor<1x16x4x4xf16>
}

// -----

// Views stack on an epilogue operand as on the anchor's: a flat NHWC residual
// is expanded and transposed inside the kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: tensor<16xf16>, %[[RF:[a-z0-9]+]]: tensor<1x16x16xf16>) -> tensor<1x16x4x4xf16>
// CHECK: hip.conv
// CHECK: %[[RH:.*]] = tensor.expand_shape %[[RF]]
// CHECK: %[[RT:.*]] = hip.transpose({{.*}}) ins(%[[RH]]
// CHECK: hip.add({{.*}}) ins(%{{.*}}, %[[RT]]

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.expand_shape
// CHECK-NOT: hip.transpose
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %rf: tensor<1x16x16xf16>) -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %rh = tensor.expand_shape %rf [[0], [1, 2], [3]] output_shape [1, 4, 4, 16]
      : tensor<1x16x16xf16> into tensor<1x4x4x16xf16>
  %re = tensor.empty() : tensor<1x16x4x4xf16>
  %rt = hip.transpose(%ctx) ins(%rh : tensor<1x4x4x16xf16>)
      outs(%re : tensor<1x16x4x4xf16>) {perm = [0, 3, 1, 2]} : tensor<1x16x4x4xf16>
  %ae = tensor.empty() : tensor<1x16x4x4xf16>
  %a = hip.add(%ctx) ins(%c, %rt : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
      outs(%ae : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %a : tensor<1x16x4x4xf16>
}

// -----

// A transposed conv output that is both returned and read by a residual add
// stays in its own kernel. That kernel also takes the add, which reads the
// other conv's transposed output, and returns both values. The other conv
// writes its own transposed result, so no transpose stays outside.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: %[[K1:.*]] = hip.rocmlir
// CHECK-SAME: outs({{.*}} : tensor<1x4x4x16xf16>)
// CHECK-NOT: hip.transpose
// CHECK: %[[K2:[0-9]+]]{{(:2)?}} = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins({{.*}}, %[[K1]] :
// CHECK: return %[[K2]]#1, %[[K2]]#0
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %x2: tensor<1x8x4x4xf16>, %w: tensor<16x8x3x3xf16>,
                      %b: tensor<16xf16>)
    -> (tensor<1x4x4x16xf16>, tensor<1x4x4x16xf16>) {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %te = tensor.empty() : tensor<1x4x4x16xf16>
  %t = hip.transpose(%ctx) ins(%c : tensor<1x16x4x4xf16>)
      outs(%te : tensor<1x4x4x16xf16>) {perm = [0, 2, 3, 1]} : tensor<1x4x4x16xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %c2 = hip.conv(%ctx) ins(%x2, %w, %b : tensor<1x8x4x4xf16>,
                                         tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e2 : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %t2e = tensor.empty() : tensor<1x4x4x16xf16>
  %t2 = hip.transpose(%ctx) ins(%c2 : tensor<1x16x4x4xf16>)
      outs(%t2e : tensor<1x4x4x16xf16>) {perm = [0, 2, 3, 1]} : tensor<1x4x4x16xf16>
  %ae = tensor.empty() : tensor<1x4x4x16xf16>
  %a = hip.add(%ctx) ins(%t2, %t : tensor<1x4x4x16xf16>, tensor<1x4x4x16xf16>)
      outs(%ae : tensor<1x4x4x16xf16>) -> tensor<1x4x4x16xf16>
  return %a, %t : tensor<1x4x4x16xf16>, tensor<1x4x4x16xf16>
}

// -----

// The epilogue runs through a reshape of the conv result: a 1-D conv widened
// to 2-D is collapsed back before its residual add, and the add joins the
// kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: %[[R:[a-z0-9]+]]: tensor<1x16x4xf16>) -> tensor<1x16x4xf16>
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[V:.*]] = tensor.collapse_shape %[[C]]
// CHECK: hip.add({{.*}}) ins(%[[V]], %[[R]]

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.collapse_shape
// CHECK-NOT: hip.add
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x1x4xf16>,
                      %w: tensor<16x8x1x3xf16>, %b: tensor<16xf16>,
                      %r: tensor<1x16x4xf16>) -> tensor<1x16x4xf16> {
  %e = tensor.empty() : tensor<1x16x1x4xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x1x4xf16>,
                                       tensor<16x8x1x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x1x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 3],
       pads = [0, 1, 0, 1], strides = [1, 1]} : tensor<1x16x1x4xf16>
  %v = tensor.collapse_shape %c [[0], [1], [2, 3]]
      : tensor<1x16x1x4xf16> into tensor<1x16x4xf16>
  %ae = tensor.empty() : tensor<1x16x4xf16>
  %a = hip.add(%ctx) ins(%v, %r : tensor<1x16x4xf16>, tensor<1x16x4xf16>)
      outs(%ae : tensor<1x16x4xf16>) -> tensor<1x16x4xf16>
  return %a : tensor<1x16x4xf16>
}

// -----

// Views stack on the way out as on the way in: the NCHW result is transposed
// to NHWC and flattened to a token sequence before the add.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x16x16xf16>
// CHECK: hip.conv
// CHECK: hip.transpose
// CHECK: tensor.collapse_shape
// CHECK: hip.add

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK-NOT: tensor.collapse_shape
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %r: tensor<1x16x16xf16>) -> tensor<1x16x16xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %te = tensor.empty() : tensor<1x4x4x16xf16>
  %t = hip.transpose(%ctx) ins(%c : tensor<1x16x4x4xf16>)
      outs(%te : tensor<1x4x4x16xf16>) {perm = [0, 2, 3, 1]} : tensor<1x4x4x16xf16>
  %v = tensor.collapse_shape %t [[0], [1, 2], [3]]
      : tensor<1x4x4x16xf16> into tensor<1x16x16xf16>
  %ae = tensor.empty() : tensor<1x16x16xf16>
  %a = hip.add(%ctx) ins(%v, %r : tensor<1x16x16xf16>, tensor<1x16x16xf16>)
      outs(%ae : tensor<1x16x16xf16>) -> tensor<1x16x16xf16>
  return %a : tensor<1x16x16xf16>
}

// -----

// rocMLIR cannot invert a broadcast of the conv result, so the forward chain
// stops before it and the kernel holds only the conv.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x16x1x1xf16>
// CHECK-NOT: hip.expand
// CHECK-NOT: hip.add

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK: hip.expand
// CHECK: hip.add
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x1x1xf16>,
                      %w: tensor<16x8x1x1xf16>, %b: tensor<16xf16>,
                      %r: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x1x1xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x1x1xf16>,
                                       tensor<16x8x1x1xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x1x1xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x1x1xf16>
  %shape = arith.constant dense<[1, 16, 4, 4]> : tensor<4xi64>
  %be = tensor.empty() : tensor<1x16x4x4xf16>
  %bc = hip.expand(%ctx) ins(%c, %shape : tensor<1x16x1x1xf16>, tensor<4xi64>)
      outs(%be : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  %ae = tensor.empty() : tensor<1x16x4x4xf16>
  %a = hip.add(%ctx) ins(%bc, %r : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
      outs(%ae : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %a : tensor<1x16x4x4xf16>
}

// -----

// A slice that is the conv result's only reader goes into the kernel: the
// conv computes every channel either way, and the kernel stores only the ones
// the slice keeps. The add after the slice stays outside.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x8x4x4xf16>
// CHECK: hip.conv
// CHECK: tensor.extract_slice
// CHECK-NOT: hip.add
// CHECK: return

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK: hip.rocmlir
// CHECK-NOT: tensor.extract_slice
// CHECK: hip.add
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %r: tensor<1x8x4x4xf16>) -> tensor<1x8x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %v = tensor.extract_slice %c[0, 0, 0, 0] [1, 8, 4, 4] [1, 1, 1, 1]
      : tensor<1x16x4x4xf16> to tensor<1x8x4x4xf16>
  %ae = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.add(%ctx) ins(%v, %r : tensor<1x8x4x4xf16>, tensor<1x8x4x4xf16>)
      outs(%ae : tensor<1x8x4x4xf16>) -> tensor<1x8x4x4xf16>
  return %a : tensor<1x8x4x4xf16>
}

// -----

// QDQ around a float conv: the dequantize of the activation is the kernel's
// prologue and the quantize after the activation function its epilogue, so
// the kernel reads and writes ui8. The rank-0 scale and zero point are
// inline constants cloned into the kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[XQ:[a-z0-9]+]]: tensor<1x8x4x4xui8>, %{{.*}}: tensor<16x8x3x3xf32>, %{{.*}}: tensor<16xf32>) -> tensor<1x16x4x4xui8>
// CHECK: hip.dequantize_linear({{.*}}) ins(%[[XQ]]
// CHECK: hip.conv
// CHECK: hip.leaky_relu
// CHECK: %[[Q:.*]] = hip.quantize_linear
// CHECK: return %[[Q]]

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.dequantize_linear
// CHECK-NOT: hip.quantize_linear
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %xq: tensor<1x8x4x4xui8>,
                      %w: tensor<16x8x3x3xf32>, %b: tensor<16xf32>)
    -> tensor<1x16x4x4xui8> {
  %s = hip.constant {value = dense<1.250000e-02> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %de = tensor.empty() : tensor<1x8x4x4xf32>
  %x = hip.dequantize_linear(%ctx) ins(%xq, %s : tensor<1x8x4x4xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%de : tensor<1x8x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x8x4x4xf32>
  %e = tensor.empty() : tensor<1x16x4x4xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf32>,
                                       tensor<16x8x3x3xf32>, tensor<16xf32>)
      outs(%e : tensor<1x16x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf32>
  %le = tensor.empty() : tensor<1x16x4x4xf32>
  %l = hip.leaky_relu(%ctx) ins(%c : tensor<1x16x4x4xf32>)
      outs(%le : tensor<1x16x4x4xf32>) {alpha = 2.000000e-01 : f64}
      : tensor<1x16x4x4xf32>
  %qe = tensor.empty() : tensor<1x16x4x4xui8>
  %q = hip.quantize_linear(%ctx) ins(%l, %s : tensor<1x16x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%qe : tensor<1x16x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x16x4x4xui8>
  return %q : tensor<1x16x4x4xui8>
}

// -----

// A dequantize after the epilogue's quantize would widen the kernel output
// back to f32, so the chain stops at the quantize; the dequantize waits for
// the kernel that reads it. A quantize that wraps (saturate = 0) has no TOSA
// lowering and is not taken either.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x16x4x4xui8>
// CHECK: hip.quantize_linear
// CHECK-NOT: hip.dequantize_linear
// CHECK: return
// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x16x4x4xf32>
// CHECK-NOT: hip.quantize_linear

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK: hip.dequantize_linear
// CHECK: hip.rocmlir
// CHECK: hip.quantize_linear{{.*}}saturate = 0
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf32>,
                      %w: tensor<16x8x3x3xf32>, %b: tensor<16xf32>)
    -> (tensor<1x16x4x4xf32>, tensor<1x16x4x4xui8>) {
  %s = hip.constant {value = dense<1.250000e-02> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %e = tensor.empty() : tensor<1x16x4x4xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf32>,
                                       tensor<16x8x3x3xf32>, tensor<16xf32>)
      outs(%e : tensor<1x16x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf32>
  %qe = tensor.empty() : tensor<1x16x4x4xui8>
  %q = hip.quantize_linear(%ctx) ins(%c, %s : tensor<1x16x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%qe : tensor<1x16x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x16x4x4xui8>
  %de = tensor.empty() : tensor<1x16x4x4xf32>
  %d = hip.dequantize_linear(%ctx) ins(%q, %s : tensor<1x16x4x4xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%de : tensor<1x16x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x16x4x4xf32>
  %e2 = tensor.empty() : tensor<1x16x4x4xf32>
  %c2 = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf32>,
                                        tensor<16x8x3x3xf32>, tensor<16xf32>)
      outs(%e2 : tensor<1x16x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf32>
  %qe2 = tensor.empty() : tensor<1x16x4x4xui8>
  %q2 = hip.quantize_linear(%ctx) ins(%c2, %s : tensor<1x16x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%qe2 : tensor<1x16x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 0 : i64} : tensor<1x16x4x4xui8>
  return %d, %q2 : tensor<1x16x4x4xf32>, tensor<1x16x4x4xui8>
}

// -----

// A quantize with a second reader keeps running, so the conv's kernel takes
// only its own dequantize and reads the ui8 tensor the quantize writes.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[XQ:[a-z0-9]+]]: tensor<1x8x4x4xui8>,
// CHECK-NOT: hip.quantize_linear
// CHECK: hip.dequantize_linear({{.*}}) ins(%[[XQ]]
// CHECK: hip.conv

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[Q:.*]] = hip.quantize_linear
// CHECK: hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins(%[[Q]],
// CHECK: return {{.*}}, %[[Q]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf32>,
                      %w: tensor<16x8x3x3xf32>, %b: tensor<16xf32>)
    -> (tensor<1x16x4x4xf32>, tensor<1x8x4x4xui8>) {
  %s = hip.constant {value = dense<1.250000e-02> : tensor<f32>} : tensor<f32>
  %zp = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %qe = tensor.empty() : tensor<1x8x4x4xui8>
  %q = hip.quantize_linear(%ctx) ins(%x, %s : tensor<1x8x4x4xf32>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%qe : tensor<1x8x4x4xui8>)
      {axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64,
       saturate = 1 : i64} : tensor<1x8x4x4xui8>
  %de = tensor.empty() : tensor<1x8x4x4xf32>
  %d = hip.dequantize_linear(%ctx) ins(%q, %s : tensor<1x8x4x4xui8>, tensor<f32>)
      zero_point(%zp : tensor<ui8>) outs(%de : tensor<1x8x4x4xf32>)
      {axis = 1 : i64, block_size = 0 : i64} : tensor<1x8x4x4xf32>
  %e = tensor.empty() : tensor<1x16x4x4xf32>
  %c = hip.conv(%ctx) ins(%d, %w, %b : tensor<1x8x4x4xf32>,
                                       tensor<16x8x3x3xf32>, tensor<16xf32>)
      outs(%e : tensor<1x16x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf32>
  return %c, %q : tensor<1x16x4x4xf32>, tensor<1x8x4x4xui8>
}

// -----

// A conv result with a reader outside the kernel still takes its epilogue. The
// kernel returns the conv result as well, and the outside reader, which sat
// between the conv and the epilogue, moves below the dispatch.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> (tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[S:.*]] = hip.sigmoid({{.*}}) ins(%[[C]]
// CHECK: return %[[C]], %[[S]]

// CHECK-LABEL: func.func @main_graph
// CHECK-DAG: %[[EC:.*]] = tensor.empty() : tensor<1x16x4x4xf16>
// CHECK-DAG: %[[ES:.*]] = tensor.empty() : tensor<1x16x4x4xf16>
// CHECK: %[[R:.*]]:2 = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins({{.*}}) outs(%[[EC]], %[[ES]] : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
// CHECK: %[[N:.*]] = hip.isnan({{.*}}) ins(%[[R]]#0
// CHECK: return %[[R]]#1, %[[N]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> (tensor<1x16x4x4xf16>, tensor<1x16x4x4xi1>) {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %ne = tensor.empty() : tensor<1x16x4x4xi1>
  %n = hip.isnan(%ctx) ins(%c : tensor<1x16x4x4xf16>)
      outs(%ne : tensor<1x16x4x4xi1>) : tensor<1x16x4x4xi1>
  %se = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.sigmoid(%ctx) ins(%c : tensor<1x16x4x4xf16>)
      outs(%se : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  return %s, %n : tensor<1x16x4x4xf16>, tensor<1x16x4x4xi1>
}

// -----

// A value in the middle of the epilogue escapes: the residual sum is a graph
// output and also feeds the activation. The kernel returns both, in chain
// order.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%{{.*}}: tensor<1x8x4x4xf16>, %{{.*}}: tensor<16x8x3x3xf16>, %{{.*}}: tensor<16xf16>, %[[RES:.*]]: tensor<1x16x4x4xf16>) -> (tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins(%[[C]], %[[RES]]
// CHECK: %[[T:.*]] = hip.tanh({{.*}}) ins(%[[A]]
// CHECK: return %[[A]], %[[T]]

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[R:.*]]:2 = hip.rocmlir
// CHECK: return %[[R]]#1, %[[R]]#0
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>,
                      %res: tensor<1x16x4x4xf16>)
    -> (tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %ae = tensor.empty() : tensor<1x16x4x4xf16>
  %a = hip.add(%ctx) ins(%c, %res : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
      outs(%ae : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  %te = tensor.empty() : tensor<1x16x4x4xf16>
  %t = hip.tanh(%ctx) ins(%a : tensor<1x16x4x4xf16>)
      outs(%te : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  return %t, %a : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>
}

// -----

// An epilogue operand computed outside from the conv result would make the
// kernel read its own output, so the add stays outside and the kernel holds
// the conv alone.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x16x4x4xf16>
// CHECK-NOT: hip.add
// CHECK: return

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[R:.*]] = hip.rocmlir
// CHECK: %[[N:.*]] = hip.isnan({{.*}}) ins(%[[R]]
// CHECK: %[[W:.*]] = hip.where({{.*}}) ins(%[[N]], %[[R]], %[[R]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %ne = tensor.empty() : tensor<1x16x4x4xi1>
  %n = hip.isnan(%ctx) ins(%c : tensor<1x16x4x4xf16>)
      outs(%ne : tensor<1x16x4x4xi1>) : tensor<1x16x4x4xi1>
  %we = tensor.empty() : tensor<1x16x4x4xf16>
  %r = hip.where(%ctx) ins(%n, %c, %c : tensor<1x16x4x4xi1>,
                       tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
      outs(%we : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  return %r : tensor<1x16x4x4xf16>
}

// -----

// SiLU written out as x * sigmoid(x): the conv result has two readers, both
// in the kernel, so nothing escapes and the kernel has one result.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: -> tensor<1x16x4x4xf16>
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[S:.*]] = hip.sigmoid({{.*}}) ins(%[[C]]
// CHECK: %[[M:.*]] = hip.mul({{.*}}) ins(%[[C]], %[[S]]
// CHECK: return %[[M]] :

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[R:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins({{.*}}) outs(%{{.*}} : tensor<1x16x4x4xf16>)
// CHECK-NEXT: return %[[R]]
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x8x4x4xf16>,
                                       tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %se = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.sigmoid(%ctx) ins(%c : tensor<1x16x4x4xf16>)
      outs(%se : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  %me = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.mul(%ctx) ins(%c, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>)
      outs(%me : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %m : tensor<1x16x4x4xf16>
}

// -----

// A relu between two convolutions belongs to the first conv's epilogue, not
// the second conv's prologue: as an epilogue it runs once per output element,
// as a prologue on every load. The claim holds whichever conv the driver
// outlines first.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: tensor<16x8x3x3xf16>
// CHECK: hip.conv
// CHECK: hip.max
// CHECK: return
// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: tensor<16x16x1x1xf16>
// CHECK: hip.conv
// CHECK-NOT: hip.max
// CHECK: return

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.max
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x1x1xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x8x4x4xf16>,
                                           tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e0 : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %re = tensor.empty() : tensor<1x16x4x4xf16>
  %r = hip.max(%ctx) ins(%c0, %zero : tensor<1x16x4x4xf16>, tensor<f16>)
      outs(%re : tensor<1x16x4x4xf16>) : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %c1 = hip.conv(%ctx) ins(%r, %w1, %b1 : tensor<1x16x4x4xf16>,
                                          tensor<16x16x1x1xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c1 : tensor<1x16x4x4xf16>
}

// -----

// An erf GELU behind a reshape reads the reshaped matmul result twice. Both
// readers join the chain, so the reshape and the whole GELU go in the kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: hip.matmul
// CHECK: tensor.expand_shape
// CHECK: hip.mul
// CHECK: hip.erf
// CHECK: hip.add
// CHECK: %[[G:.*]] = hip.mul
// CHECK: return %[[G]]

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.erf
// CHECK: hip.rocmlir
// CHECK-NOT: hip.mul
func.func @main_graph(%ctx: !hip.context, %a: tensor<8x16xf16>,
                      %b: tensor<16x32xf16>) -> tensor<1x8x32xf16> {
  %scale = hip.constant {value = dense<7.070310e-01> : tensor<f16>} : tensor<f16>
  %one = hip.constant {value = dense<1.000000e+00> : tensor<f16>} : tensor<f16>
  %e = tensor.empty() : tensor<8x32xf16>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<8x16xf16>, tensor<16x32xf16>)
      outs(%e : tensor<8x32xf16>) : tensor<8x32xf16>
  %v = tensor.expand_shape %m [[0, 1], [2]] output_shape [1, 8, 32]
      : tensor<8x32xf16> into tensor<1x8x32xf16>
  %se = tensor.empty() : tensor<1x8x32xf16>
  %s = hip.mul(%ctx) ins(%v, %scale : tensor<1x8x32xf16>, tensor<f16>)
      outs(%se : tensor<1x8x32xf16>) -> tensor<1x8x32xf16>
  %ee = tensor.empty() : tensor<1x8x32xf16>
  %erf = hip.erf(%ctx) ins(%s : tensor<1x8x32xf16>)
      outs(%ee : tensor<1x8x32xf16>) : tensor<1x8x32xf16>
  %ae = tensor.empty() : tensor<1x8x32xf16>
  %add = hip.add(%ctx) ins(%erf, %one : tensor<1x8x32xf16>, tensor<f16>)
      outs(%ae : tensor<1x8x32xf16>) -> tensor<1x8x32xf16>
  %ge = tensor.empty() : tensor<1x8x32xf16>
  %g = hip.mul(%ctx) ins(%v, %add : tensor<1x8x32xf16>, tensor<1x8x32xf16>)
      outs(%ge : tensor<1x8x32xf16>) -> tensor<1x8x32xf16>
  return %g : tensor<1x8x32xf16>
}

// -----

// A reshape that is also a graph output has no init to be a kernel result
// from, so it ends the chain and its readers stay outside.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: hip.matmul
// CHECK-NOT: hip.erf
// CHECK: return

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[R:.*]] = hip.rocmlir
// CHECK: %[[V:.*]] = tensor.expand_shape %[[R]]
// CHECK: hip.erf({{.*}}) ins(%[[V]]
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %a: tensor<8x16xf16>,
                      %b: tensor<16x32xf16>)
    -> (tensor<1x8x32xf16>, tensor<1x8x32xf16>) {
  %e = tensor.empty() : tensor<8x32xf16>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<8x16xf16>, tensor<16x32xf16>)
      outs(%e : tensor<8x32xf16>) : tensor<8x32xf16>
  %v = tensor.expand_shape %m [[0, 1], [2]] output_shape [1, 8, 32]
      : tensor<8x32xf16> into tensor<1x8x32xf16>
  %ee = tensor.empty() : tensor<1x8x32xf16>
  %erf = hip.erf(%ctx) ins(%v : tensor<1x8x32xf16>)
      outs(%ee : tensor<1x8x32xf16>) : tensor<1x8x32xf16>
  return %v, %erf : tensor<1x8x32xf16>, tensor<1x8x32xf16>
}

// -----

// Two chains with the same ops share this module, so the suffixes are _0 and
// _1. The later kernel is outlined first and takes _0.

// CHECK-DAG: func.func @mlir_conv_0
// CHECK-DAG: func.func @mlir_conv_1

// CHECK-LABEL: func.func @main_graph
// CHECK-DAG: hip.rocmlir(%{{.*}}) @mlir_conv_0
// CHECK-DAG: hip.rocmlir(%{{.*}}) @mlir_conv_1
func.func @main_graph(%ctx: !hip.context, %in0: tensor<1x8x4x4xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %in1: tensor<1x8x4x4xf16>, %w1: tensor<16x8x3x3xf16>,
                      %b1: tensor<16xf16>)
    -> (tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) {
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %c0 = hip.conv(%ctx) ins(%in0, %w0, %b0 : tensor<1x8x4x4xf16>,
                                         tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e0 : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %c1 = hip.conv(%ctx) ins(%in1, %w1, %b1 : tensor<1x8x4x4xf16>,
                                         tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c0, %c1 : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>
}

// -----

// The suffix also skips a symbol the input already has. A fresh counter would
// pick mlir_conv_0 again and the module verifier would reject it.

func.func @mlir_conv_0() {
  return
}

// CHECK-DAG: func.func @mlir_conv_0
// CHECK-DAG: func.func @mlir_conv_1

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_1
// CHECK-NOT: hip.rocmlir(%{{.*}}) @mlir_conv_0
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x4xf16>,
                      %w: tensor<16x8x3x3xf16>, %b: tensor<16xf16>)
    -> tensor<1x16x4x4xf16> {
  %e = tensor.empty() : tensor<1x16x4x4xf16>
  %c = hip.conv(%ctx) ins(%in, %w, %b : tensor<1x8x4x4xf16>,
                                        tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e : tensor<1x16x4x4xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  return %c : tensor<1x16x4x4xf16>
}

// -----

// Static int4 MatMulNBits splits into unpack, a blocked dequant, and a
// transposed matmul, then all three are outlined. The omitted zero point
// becomes a constant 8 inside the kernel. The packed blob stays outside,
// flattened from [N, k_blocks, blob] to [N, K/2].

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[A:.*]]: tensor<2x16xf16>, %[[PACKED:.*]]: tensor<2x8xui8>, %[[SCALES:.*]]: tensor<2x1xf16>)
// CHECK: %[[CTX:.*]] = ub.poison : !hip.context
// CHECK: hip.unpack_int4(%[[CTX]]) ins(%[[PACKED]] : tensor<2x8xui8>)
// CHECK: hip.constant
// CHECK-SAME: dense<8.000000e+00> : tensor<2x1xf16>
// CHECK: hip.dequantize_linear
// CHECK-SAME: block_size = 16
// CHECK: hip.matmul
// CHECK-SAME: transB = 1
// CHECK-NOT: hip.matmul_nbits

// CHECK-LABEL: func.func @main_graph
// CHECK: tensor.collapse_shape
// CHECK-SAME: tensor<2x8xui8>
// CHECK: hip.rocmlir
// CHECK-NOT: hip.matmul_nbits
// CHECK-NOT: hip.unpack_int4
func.func @main_graph(%ctx: !hip.context, %a: tensor<2x16xf16>,
                      %b: tensor<2x1x8xui8>, %scales: tensor<2x1xf16>)
    -> tensor<2x2xf16> {
  %e = tensor.empty() : tensor<2x2xf16>
  %r = hip.matmul_nbits(%ctx) ins(%a, %b, %scales :
        tensor<2x16xf16>, tensor<2x1x8xui8>, tensor<2x1xf16>)
        outs(%e : tensor<2x2xf16>)
        {K = 16 : i64, N = 2 : i64, bits = 4 : i64, block_size = 16 : i64,
         accuracy_level = 0 : i64, zp_elem_size = 0 : i64} : tensor<2x2xf16>
  return %r : tensor<2x2xf16>
}

// -----

// Bias and a following GELU stay in the same kernel. An explicit zero point
// is a kernel argument rather than the constant 8.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[A:.*]]: tensor<2x16xf16>, %[[BIAS:.*]]: tensor<2xf16>, %[[PACKED:.*]]: tensor<2x8xui8>, %[[SCALES:.*]]: tensor<2x1xf16>, %[[ZP:.*]]: tensor<2x1xf16>)
// CHECK: hip.unpack_int4
// CHECK: hip.dequantize_linear
// CHECK: hip.matmul
// CHECK-SAME: transB = 1
// CHECK: hip.add
// CHECK: hip.gelu
// CHECK-NOT: hip.constant
// CHECK-NOT: hip.matmul_nbits

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir
// CHECK-NOT: hip.matmul_nbits
// CHECK-NOT: hip.unpack_int4
func.func @main_graph(%ctx: !hip.context, %a: tensor<2x16xf16>,
                      %b: tensor<2x1x8xui8>, %scales: tensor<2x1xf16>,
                      %zp: tensor<2x1xf16>, %bias: tensor<2xf16>)
    -> tensor<2x2xf16> {
  %e = tensor.empty() : tensor<2x2xf16>
  %r = hip.matmul_nbits(%ctx) ins(%a, %b, %scales :
        tensor<2x16xf16>, tensor<2x1x8xui8>, tensor<2x1xf16>)
        zero_points(%zp : tensor<2x1xf16>)
        bias(%bias : tensor<2xf16>)
        outs(%e : tensor<2x2xf16>)
        {K = 16 : i64, N = 2 : i64, bits = 4 : i64, block_size = 16 : i64,
         accuracy_level = 0 : i64, zp_elem_size = 2 : i64} : tensor<2x2xf16>
  %ge = tensor.empty() : tensor<2x2xf16>
  %g = hip.gelu(%ctx) ins(%r : tensor<2x2xf16>) outs(%ge : tensor<2x2xf16>)
      : tensor<2x2xf16>
  return %g : tensor<2x2xf16>
}

// -----

// A dynamic activation never forms the rock kernel.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.matmul_nbits
// CHECK-NOT: hip.rocmlir
// CHECK-NOT: hip.unpack_int4
func.func @main_graph(%ctx: !hip.context, %a: tensor<?x16xf16>,
                      %b: tensor<2x1x8xui8>, %scales: tensor<2x1xf16>,
                      %init: tensor<?x2xf16>) -> tensor<?x2xf16> {
  %r = hip.matmul_nbits(%ctx) ins(%a, %b, %scales :
        tensor<?x16xf16>, tensor<2x1x8xui8>, tensor<2x1xf16>)
        outs(%init : tensor<?x2xf16>)
        {K = 16 : i64, N = 2 : i64, bits = 4 : i64, block_size = 16 : i64,
         accuracy_level = 0 : i64, zp_elem_size = 0 : i64} : tensor<?x2xf16>
  return %r : tensor<?x2xf16>
}

// -----

// A single-use hip.dequant_bnb4 stays in main_graph. Absorbing it makes
// HipToTosa emit a tosa.gather of the codebook, which rocMLIR rejects. The
// outlined matmul reads the dequantized f32 weight. transB swaps the [N, K]
// dequant result into the matmul's [K, N] weight.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK: hip.matmul
// CHECK-SAME: tensor<2x8xf32>, tensor<4x8xf32>
// CHECK-NOT: hip.dequant_bnb4

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.dequant_bnb4
// CHECK: hip.rocmlir
// CHECK-SAME: tensor<2x8xf32>, tensor<4x8xf32>
// CHECK-NOT: tensor<16xui8>
func.func @main_graph(%ctx: !hip.context, %a: tensor<2x8xf32>,
                      %packed: tensor<16xui8>, %absmax: tensor<2xf32>)
    -> tensor<2x4xf32> {
  %weight = tensor.empty() : tensor<4x8xf32>
  %w = hip.dequant_bnb4(%ctx) ins(%packed, %absmax :
      tensor<16xui8>, tensor<2xf32>) outs(%weight : tensor<4x8xf32>)
      {K = 8 : i64, N = 4 : i64, block_size = 16 : i64, quant_type = 1 : i64}
      : tensor<4x8xf32>
  %e = tensor.empty() : tensor<2x4xf32>
  %c = hip.matmul(%ctx) ins(%a, %w : tensor<2x8xf32>, tensor<4x8xf32>)
      outs(%e : tensor<2x4xf32>)
      {transA = 0 : i64, transB = 1 : i64} : tensor<2x4xf32>
  return %c : tensor<2x4xf32>
}

// -----

// A file-backed zero point is Pure and operand-free, but it has no dense
// value for HIP-to-TOSA. It stays a kernel argument instead of being cloned
// into the rock kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[A:.*]]: tensor<2x16xf16>, %[[PACKED:.*]]: tensor<2x8xui8>, %[[SCALES:.*]]: tensor<2x1xf16>, %[[ZP:.*]]: tensor<2x1xf16>)
// CHECK-NOT: hip.constant
// CHECK: hip.unpack_int4
// CHECK: hip.dequantize_linear
// CHECK: hip.matmul
// CHECK-SAME: transB = 1
// CHECK-NOT: hip.constant

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.constant
// CHECK-SAME: location = "zp.bin"
// CHECK: hip.rocmlir
// CHECK-NOT: hip.matmul_nbits
// CHECK-NOT: hip.unpack_int4
func.func @main_graph(%ctx: !hip.context, %a: tensor<2x16xf16>,
                      %b: tensor<2x1x8xui8>, %scales: tensor<2x1xf16>)
    -> tensor<2x2xf16> {
  %zp = hip.constant {location = "zp.bin", offset = 0 : i64, size = 4 : i64}
      : tensor<2x1xf16>
  %e = tensor.empty() : tensor<2x2xf16>
  %r = hip.matmul_nbits(%ctx) ins(%a, %b, %scales :
        tensor<2x16xf16>, tensor<2x1x8xui8>, tensor<2x1xf16>)
        zero_points(%zp : tensor<2x1xf16>)
        outs(%e : tensor<2x2xf16>)
        {K = 16 : i64, N = 2 : i64, bits = 4 : i64, block_size = 16 : i64,
         accuracy_level = 0 : i64, zp_elem_size = 2 : i64} : tensor<2x2xf16>
  return %r : tensor<2x2xf16>
}

// -----

// A memory-backed zero point is the same kind of carrier: no dense value,
// so the outlined kernel receives it as an argument.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[A:.*]]: tensor<2x16xf16>, %[[PACKED:.*]]: tensor<2x8xui8>, %[[SCALES:.*]]: tensor<2x1xf16>, %[[ZP:.*]]: tensor<2x1xf16>)
// CHECK-NOT: hip.constant
// CHECK: hip.unpack_int4
// CHECK: hip.dequantize_linear
// CHECK-NOT: memory_address

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.constant
// CHECK-SAME: memory_address = 4096
// CHECK: hip.rocmlir
// CHECK-NOT: hip.matmul_nbits
func.func @main_graph(%ctx: !hip.context, %a: tensor<2x16xf16>,
                      %b: tensor<2x1x8xui8>, %scales: tensor<2x1xf16>)
    -> tensor<2x2xf16> {
  %zp = hip.constant {memory_address = 4096 : i64, size = 4 : i64}
      : tensor<2x1xf16>
  %e = tensor.empty() : tensor<2x2xf16>
  %r = hip.matmul_nbits(%ctx) ins(%a, %b, %scales :
        tensor<2x16xf16>, tensor<2x1x8xui8>, tensor<2x1xf16>)
        zero_points(%zp : tensor<2x1xf16>)
        outs(%e : tensor<2x2xf16>)
        {K = 16 : i64, N = 2 : i64, bits = 4 : i64, block_size = 16 : i64,
         accuracy_level = 0 : i64, zp_elem_size = 2 : i64} : tensor<2x2xf16>
  return %r : tensor<2x2xf16>
}

// -----

// A nearest 2x upsample that the epilogue Add reads (the top-down path of a
// feature pyramid): the kernel reads the smaller tensor and rebuilds the
// repeat as a view; hip.resize is not launched.
// CHECK-LABEL: func.func @mlir_conv_add_{{[0-9]+}}
// CHECK-SAME: (%{{.*}}: tensor<1x8x16x16xf16>, %{{.*}}: tensor<4x8x1x1xf16>, %[[P:.*]]: tensor<1x4x8x8xf16>)
// CHECK: tensor.expand_shape %[[P]] {{\[}}[0], [1], [2, 3], [4, 5]] output_shape [1, 4, 8, 1, 8, 1]
// CHECK: hip.expand
// CHECK: %[[V:.*]] = tensor.collapse_shape %{{.*}} {{\[}}[0], [1], [2, 3], [4, 5]] : tensor<1x4x8x2x8x2xf16> into tensor<1x4x16x16xf16>
// CHECK: %[[C:.*]] = hip.conv
// CHECK: hip.add(%{{.*}}) ins(%[[C]], %[[V]] :
// CHECK-NOT: hip.resize
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.resize
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_add_{{[0-9]+}} ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x8x16x16xf16>, tensor<4x8x1x1xf16>, tensor<1x4x8x8xf16>)
// CHECK-NOT: hip.resize
func.func @main_graph(%ctx: !hip.context,
    %x: tensor<1x8x16x16xf16>, %w: tensor<4x8x1x1xf16>,
    %p: tensor<1x4x8x8xf16>) -> tensor<1x4x16x16xf16> {
  %e = tensor.empty() : tensor<1x4x16x16xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x16x16xf16>, tensor<4x8x1x1xf16>)
      outs(%e : tensor<1x4x16x16xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x16x16xf16>
  %er = tensor.empty() : tensor<1x4x16x16xf16>
  %r = hip.resize(%ctx) ins(%p : tensor<1x4x8x8xf16>)
      outs(%er : tensor<1x4x16x16xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 2 : i64}
      : tensor<1x4x16x16xf16>
  %ea = tensor.empty() : tensor<1x4x16x16xf16>
  %y = hip.add(%ctx) ins(%c, %r : tensor<1x4x16x16xf16>, tensor<1x4x16x16xf16>)
      outs(%ea : tensor<1x4x16x16xf16>) -> tensor<1x4x16x16xf16>
  return %y : tensor<1x4x16x16xf16>
}

// -----

// The upsample also feeds another reader, so it is written out either way and
// the epilogue reads the full-size result.
// CHECK-LABEL: func.func @mlir_conv_add_{{[0-9]+}}
// CHECK-SAME: tensor<1x4x16x16xf16>)
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[R:.*]] = hip.resize
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_add_{{[0-9]+}} ins(%{{.*}}, %{{.*}}, %[[R]] :
// CHECK: return %{{.*}}, %[[R]]
func.func @main_graph(%ctx: !hip.context,
    %x: tensor<1x8x16x16xf16>, %w: tensor<4x8x1x1xf16>,
    %p: tensor<1x4x8x8xf16>) -> (tensor<1x4x16x16xf16>, tensor<1x4x16x16xf16>) {
  %e = tensor.empty() : tensor<1x4x16x16xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x16x16xf16>, tensor<4x8x1x1xf16>)
      outs(%e : tensor<1x4x16x16xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x4x16x16xf16>
  %er = tensor.empty() : tensor<1x4x16x16xf16>
  %r = hip.resize(%ctx) ins(%p : tensor<1x4x8x8xf16>)
      outs(%er : tensor<1x4x16x16xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 2 : i64}
      : tensor<1x4x16x16xf16>
  %ea = tensor.empty() : tensor<1x4x16x16xf16>
  %y = hip.add(%ctx) ins(%c, %r : tensor<1x4x16x16xf16>, tensor<1x4x16x16xf16>)
      outs(%ea : tensor<1x4x16x16xf16>) -> tensor<1x4x16x16xf16>
  return %y, %r : tensor<1x4x16x16xf16>, tensor<1x4x16x16xf16>
}

// -----

// A static integer nearest upsample (asymmetric, floor) in front of a
// convolution is a repeated read. The kernel receives the small tensor and
// rebuilds the 2x view; hip.resize is not launched.

// CHECK-LABEL: func.func @mlir_
// CHECK-SAME: (%[[IN:.*]]: tensor<1x4x8x8xf16>, %[[W:.*]]: tensor<8x4x3x3xf16>, %[[B:.*]]: tensor<8xf16>)
// CHECK: tensor.expand_shape %[[IN]]
// CHECK: hip.expand
// CHECK: tensor.collapse_shape
// CHECK: hip.conv
// CHECK-NOT: hip.resize

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.resize
// CHECK: hip.rocmlir
// CHECK-SAME: tensor<1x4x8x8xf16>
// CHECK-NOT: hip.resize
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w: tensor<8x4x3x3xf16>, %b: tensor<8xf16>)
    -> tensor<1x8x8x8xf16> {
  %up = tensor.empty() : tensor<1x4x16x16xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x4x8x8xf16>)
      outs(%up : tensor<1x4x16x16xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 2 : i64}
      : tensor<1x4x16x16xf16>
  %e = tensor.empty() : tensor<1x8x8x8xf16>
  %c = hip.conv(%ctx) ins(%r, %w, %b : tensor<1x4x16x16xf16>,
                                      tensor<8x4x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [2, 2]} : tensor<1x8x8x8xf16>
  return %c : tensor<1x8x8x8xf16>
}

// -----

// Linear resize is not a repeated read, so it stays a kernel and the
// convolution receives the materialized tensor.

// CHECK-LABEL: func.func @mlir_
// CHECK-SAME: tensor<1x4x16x16xf16>
// CHECK-NOT: tensor.expand_shape
// CHECK: hip.conv

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.resize
// CHECK-SAME: mode = 1
// CHECK: hip.rocmlir
// CHECK-SAME: tensor<1x4x16x16xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w: tensor<8x4x3x3xf16>, %b: tensor<8xf16>)
    -> tensor<1x8x8x8xf16> {
  %up = tensor.empty() : tensor<1x4x16x16xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x4x8x8xf16>)
      outs(%up : tensor<1x4x16x16xf16>)
      {mode = 1 : i64, coord_transform = 0 : i64, nearest_mode = 0 : i64}
      : tensor<1x4x16x16xf16>
  %e = tensor.empty() : tensor<1x8x8x8xf16>
  %c = hip.conv(%ctx) ins(%r, %w, %b : tensor<1x4x16x16xf16>,
                                      tensor<8x4x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [2, 2]} : tensor<1x8x8x8xf16>
  return %c : tensor<1x8x8x8xf16>
}

// -----

// A pointwise epilogue replaces the mul, not the convolution. The original
// convolution would still read the resize until dead intermediates are
// dropped; the absorb path must erase those first so hip.resize is not left
// live, and the outlined kernel still rebuilds the 2x view.

// CHECK-LABEL: func.func @mlir_
// CHECK-SAME: (%[[IN:.*]]: tensor<1x4x8x8xf16>, %[[W:.*]]: tensor<8x4x3x3xf16>, %[[B:.*]]: tensor<8xf16>)
// CHECK: tensor.expand_shape %[[IN]]
// CHECK: hip.expand
// CHECK: tensor.collapse_shape
// CHECK: hip.conv
// CHECK: hip.mul
// CHECK-NOT: hip.resize

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.resize
// CHECK: hip.rocmlir
// CHECK-SAME: tensor<1x4x8x8xf16>
// CHECK-NOT: hip.resize
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w: tensor<8x4x3x3xf16>, %b: tensor<8xf16>)
    -> tensor<1x8x8x8xf16> {
  %scale = hip.constant {value = dense<1.999510e-01> : tensor<f16>} : tensor<f16>
  %up = tensor.empty() : tensor<1x4x16x16xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x4x8x8xf16>)
      outs(%up : tensor<1x4x16x16xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 2 : i64}
      : tensor<1x4x16x16xf16>
  %e = tensor.empty() : tensor<1x8x8x8xf16>
  %c = hip.conv(%ctx) ins(%r, %w, %b : tensor<1x4x16x16xf16>,
                                      tensor<8x4x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [2, 2]} : tensor<1x8x8x8xf16>
  %mulInit = tensor.empty() : tensor<1x8x8x8xf16>
  %m = hip.mul(%ctx) ins(%c, %scale : tensor<1x8x8x8xf16>, tensor<f16>)
      outs(%mulInit : tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16>
  return %m : tensor<1x8x8x8xf16>
}

// -----

// A scales attribute that is not exactly the integer ratio changes
// nearest-floor sampling, so the resize stays a kernel.

// CHECK-LABEL: func.func @mlir_
// CHECK-SAME: tensor<1x4x16x16xf16>
// CHECK-NOT: tensor.expand_shape
// CHECK: hip.conv

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.resize
// CHECK-SAME: scales = [{{.*}}2.000000{{.*}}, {{.*}}2.000000{{.*}}]
// CHECK: hip.rocmlir
// CHECK-SAME: tensor<1x4x16x16xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w: tensor<8x4x3x3xf16>, %b: tensor<8xf16>)
    -> tensor<1x8x8x8xf16> {
  %up = tensor.empty() : tensor<1x4x16x16xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x4x8x8xf16>)
      outs(%up : tensor<1x4x16x16xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 2 : i64,
       scales = [1.000000e+00, 1.000000e+00, 2.0000004, 2.0000004]}
      : tensor<1x4x16x16xf16>
  %e = tensor.empty() : tensor<1x8x8x8xf16>
  %c = hip.conv(%ctx) ins(%r, %w, %b : tensor<1x4x16x16xf16>,
                                      tensor<8x4x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [2, 2]} : tensor<1x8x8x8xf16>
  return %c : tensor<1x8x8x8xf16>
}

// -----

// A 3D nearest upsample in front of a 3D convolution: each grown spatial axis
// splits into (d, 1) and broadcasts, so the view is rank 8.

// CHECK-LABEL: func.func @mlir_
// CHECK-SAME: (%[[IN:.*]]: tensor<1x4x4x8x8xf16>, %[[W:.*]]: tensor<8x4x3x3x3xf16>, %[[B:.*]]: tensor<8xf16>)
// CHECK: tensor.expand_shape %[[IN]] {{\[\[}}0], [1], [2, 3], [4, 5], [6, 7]]
// CHECK-SAME: tensor<1x4x4x1x8x1x8x1xf16>
// CHECK: hip.expand
// CHECK-SAME: tensor<1x4x4x2x8x2x8x2xf16>
// CHECK: tensor.collapse_shape
// CHECK-SAME: tensor<1x4x8x16x16xf16>
// CHECK: hip.conv
// CHECK-NOT: hip.resize

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.resize
// CHECK: hip.rocmlir
// CHECK-SAME: tensor<1x4x4x8x8xf16>
// CHECK-NOT: hip.resize
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x4x8x8xf16>,
                      %w: tensor<8x4x3x3x3xf16>, %b: tensor<8xf16>)
    -> tensor<1x8x8x16x16xf16> {
  %up = tensor.empty() : tensor<1x4x8x16x16xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x4x4x8x8xf16>)
      outs(%up : tensor<1x4x8x16x16xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 2 : i64}
      : tensor<1x4x8x16x16xf16>
  %e = tensor.empty() : tensor<1x8x8x16x16xf16>
  %c = hip.conv(%ctx) ins(%r, %w, %b : tensor<1x4x8x16x16xf16>,
                                      tensor<8x4x3x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x8x16x16xf16>)
      {dilations = [1, 1, 1], group = 1 : i64, kernel_shape = [3, 3, 3],
       pads = [1, 1, 1, 1, 1, 1], strides = [1, 1, 1]}
      : tensor<1x8x8x16x16xf16>
  return %c : tensor<1x8x8x16x16xf16>
}

// -----

// A nearest resize that grows C is not a spatial upsample, so it stays a
// kernel and the convolution receives the materialized tensor.

// CHECK-LABEL: func.func @mlir_
// CHECK-SAME: tensor<1x8x8x8xf16>
// CHECK-NOT: tensor.expand_shape
// CHECK: hip.conv

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.resize
// CHECK: hip.rocmlir
// CHECK-SAME: tensor<1x8x8x8xf16>
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w: tensor<8x8x3x3xf16>, %b: tensor<8xf16>)
    -> tensor<1x8x8x8xf16> {
  %up = tensor.empty() : tensor<1x8x8x8xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x4x8x8xf16>)
      outs(%up : tensor<1x8x8x8xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 2 : i64}
      : tensor<1x8x8x8xf16>
  %e = tensor.empty() : tensor<1x8x8x8xf16>
  %c = hip.conv(%ctx) ins(%r, %w, %b : tensor<1x8x8x8xf16>,
                                      tensor<8x8x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x8x8xf16>
  return %c : tensor<1x8x8x8xf16>
}

// -----

// The upsample reaches the convolution through a crop (Slice [1:-1] on the
// rows). The kernel takes the crop as an input view first, so the upsample is
// no longer the convolution's operand but sits behind the view. It is still a
// repeated read: the kernel receives the small tensor, and the crop reads the
// rebuilt 2x view.

// CHECK-LABEL: func.func @mlir_
// CHECK-SAME: (%[[IN:.*]]: tensor<1x4x8x8xf16>, %[[W:.*]]: tensor<8x4x3x3xf16>, %[[B:.*]]: tensor<8xf16>)
// CHECK: tensor.expand_shape %[[IN]]
// CHECK: hip.expand
// CHECK: tensor.collapse_shape
// CHECK: tensor.extract_slice
// CHECK: hip.conv
// CHECK-NOT: hip.resize

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.resize
// CHECK: hip.rocmlir
// CHECK-SAME: tensor<1x4x8x8xf16>
// CHECK-NOT: hip.resize
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w: tensor<8x4x3x3xf16>, %b: tensor<8xf16>)
    -> tensor<1x8x12x16xf16> {
  %up = tensor.empty() : tensor<1x4x16x16xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x4x8x8xf16>)
      outs(%up : tensor<1x4x16x16xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 2 : i64}
      : tensor<1x4x16x16xf16>
  %crop = tensor.extract_slice %r[0, 0, 1, 0] [1, 4, 14, 16] [1, 1, 1, 1]
      : tensor<1x4x16x16xf16> to tensor<1x4x14x16xf16>
  %e = tensor.empty() : tensor<1x8x12x16xf16>
  %c = hip.conv(%ctx) ins(%crop, %w, %b : tensor<1x4x14x16xf16>,
                                         tensor<8x4x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x12x16xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [0, 1, 0, 1], strides = [1, 1]} : tensor<1x8x12x16xf16>
  return %c : tensor<1x8x12x16xf16>
}

// -----

// The upsample behind a crop also feeds another reader, so it is written out
// either way and the kernel keeps reading the materialized tensor.

// CHECK-LABEL: func.func @mlir_
// CHECK-SAME: tensor<1x4x16x16xf16>
// CHECK-NOT: tensor.expand_shape
// CHECK: hip.conv

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.resize
// CHECK: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w: tensor<8x4x3x3xf16>, %b: tensor<8xf16>)
    -> (tensor<1x8x12x16xf16>, tensor<1x4x16x16xf16>) {
  %up = tensor.empty() : tensor<1x4x16x16xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x4x8x8xf16>)
      outs(%up : tensor<1x4x16x16xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 2 : i64}
      : tensor<1x4x16x16xf16>
  %crop = tensor.extract_slice %r[0, 0, 1, 0] [1, 4, 14, 16] [1, 1, 1, 1]
      : tensor<1x4x16x16xf16> to tensor<1x4x14x16xf16>
  %e = tensor.empty() : tensor<1x8x12x16xf16>
  %c = hip.conv(%ctx) ins(%crop, %w, %b : tensor<1x4x14x16xf16>,
                                         tensor<8x4x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x12x16xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [0, 1, 0, 1], strides = [1, 1]} : tensor<1x8x12x16xf16>
  return %c, %r : tensor<1x8x12x16xf16>, tensor<1x4x16x16xf16>
}

// -----

// A strided slice is not an input view: a kernel that took it would compute
// only the rows it keeps and drop the rest, so the crop stays outside and the
// upsample stays a hip.resize. The kernel reads the crop's result.

// CHECK-LABEL: func.func @mlir_
// CHECK-NOT: hip.expand
// CHECK-NOT: tensor.expand_shape

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.resize
// CHECK: tensor.extract_slice
// CHECK: hip.rocmlir
// CHECK-NOT: tensor.expand_shape
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w: tensor<8x4x3x3xf16>, %b: tensor<8xf16>)
    -> tensor<1x8x5x16xf16> {
  %up = tensor.empty() : tensor<1x4x16x16xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x4x8x8xf16>)
      outs(%up : tensor<1x4x16x16xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 2 : i64}
      : tensor<1x4x16x16xf16>
  %crop = tensor.extract_slice %r[0, 0, 1, 0] [1, 4, 7, 16] [1, 1, 2, 1]
      : tensor<1x4x16x16xf16> to tensor<1x4x7x16xf16>
  %e = tensor.empty() : tensor<1x8x5x16xf16>
  %c = hip.conv(%ctx) ins(%crop, %w, %b : tensor<1x4x7x16xf16>,
                                         tensor<8x4x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x5x16xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [0, 1, 0, 1], strides = [1, 1]} : tensor<1x8x5x16xf16>
  return %c : tensor<1x8x5x16xf16>
}

// -----

// round_prefer_floor repeats the input only for scales 1 and 2. At scale 3 it
// rounds o / 3 to the next pixel for some outputs, so the repeat view would
// read the wrong pixel. The upsample stays a hip.resize even behind a crop.

// CHECK-LABEL: func.func @mlir_
// CHECK-SAME: tensor<1x4x24x24xf16>
// CHECK-NOT: tensor.expand_shape

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.resize
// CHECK: hip.rocmlir
// CHECK-NOT: hip.expand
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w: tensor<8x4x3x3xf16>, %b: tensor<8xf16>)
    -> tensor<1x8x20x24xf16> {
  %up = tensor.empty() : tensor<1x4x24x24xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x4x8x8xf16>)
      outs(%up : tensor<1x4x24x24xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 0 : i64}
      : tensor<1x4x24x24xf16>
  %crop = tensor.extract_slice %r[0, 0, 1, 0] [1, 4, 22, 24] [1, 1, 1, 1]
      : tensor<1x4x24x24xf16> to tensor<1x4x22x24xf16>
  %e = tensor.empty() : tensor<1x8x20x24xf16>
  %c = hip.conv(%ctx) ins(%crop, %w, %b : tensor<1x4x22x24xf16>,
                                         tensor<8x4x3x3xf16>, tensor<8xf16>)
      outs(%e : tensor<1x8x20x24xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [0, 1, 0, 1], strides = [1, 1]} : tensor<1x8x20x24xf16>
  return %c : tensor<1x8x20x24xf16>
}
