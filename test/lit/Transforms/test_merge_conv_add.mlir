// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip-merge-conv-add: the sum of two convs becomes one conv over the
// channel concat of their inputs, with the filters side by side and the
// biases summed, wherever the form matches and the structural guards hold.
// Nothing is priced. The merged conv carries the derived mark.
//
// Test cases:
// 1. in_place        - both inputs come from kernels: no copy, merged
// 2. sampled         - 1x1 convs of stride 1 and 2: the second input is read
//                      through a step-2 slice, the merged conv has stride 1
// 3. other_readers   - other kernels read an input: merged all the same
// 4. second_reader   - a conv result with a second reader: kept
// 5. kernel_mismatch - different kernel shapes: kept
// 6. derived         - a conv with the derived mark: kept
// 7. argument_input  - an input no producer writes (a function argument)
//                      would be copied whole: kept
// 8. concat_input    - an input that another concat owns would be copied
//                      whole: kept
// 9. equal_stride    - two stride-2 convs: merged, stride kept, no step view
// 10. offset_range   - a concat of 2^32 bytes: kept
// 11. odd_channels   - an input of 9 channels does not fill whole vector
//                      loads: kept (merged with vector-bytes=0)
// 12. no_output_channels - convs with zero output channels: kept
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-merge-conv-add | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-merge-conv-add="verbose=true" 2>&1 >/dev/null | FileCheck %s --check-prefix=LOG
// RUN: hip-mlir-opt %s --split-input-file --hip-merge-conv-add="vector-bytes=0" | FileCheck %s --check-prefix=ANY

// LOG: [conv-add] site 8+16->16 @4x4: merged
// LOG: [conv-add] site 8+16->16 @4x4: merged (one input through a step view)
// LOG: [conv-add] site 8+8->16 @4x4: merged
// LOG: [conv-add] site 8+8->16 @4x4: kept (an input would be copied)
// LOG: [conv-add] site 8+8->16 @4x4: kept (an input would be copied)
// LOG: [conv-add] site 8+8->16 @4x4: merged
// LOG: [conv-add] site 32768+32768->16 @256x256: kept (above the kernel offset range)
// LOG: [conv-add] site 48+9->16 @4x4: kept (an input's channels do not fill whole vector loads)
// LOG: [conv-add] site 16+16->16 @16x16: merged
// LOG: [conv-add] site 16+16->16 @16x16: kept (an input would be copied)
// LOG: [conv-add] site 16+16->16 @16x16: kept (constants not readable)
// LOG: [conv-add] site 16+16->16 @16x16: kept (the summed bias is out of the element type's range)

// CHECK-LABEL: func.func @in_place
// CHECK: %[[A:.*]] = hip.leaky_relu(%{{.*}}) ins(%arg1 :
// CHECK: %[[B:.*]] = hip.leaky_relu(%{{.*}}) ins(%arg2 :
// CHECK-DAG: %[[W:.*]] = hip.constant {{.*}} : tensor<16x24x1x1xf16>
// CHECK-DAG: %[[BIAS:.*]] = hip.constant {value = dense<{{.*}}3.000000e+00{{.*}}> : tensor<16xf16>}
// CHECK: %[[S0:.*]] = tensor.insert_slice %[[A]] into %{{.*}}[0, 0, 0, 0] [1, 8, 4, 4] [1, 1, 1, 1]
// CHECK: %[[S1:.*]] = tensor.insert_slice %[[B]] into %[[S0]][0, 8, 0, 0] [1, 16, 4, 4] [1, 1, 1, 1]
// CHECK: %[[Y:.*]] = hip.conv(%{{.*}}) ins(%[[S1]], %[[W]], %[[BIAS]] : tensor<1x24x4x4xf16>, tensor<16x24x1x1xf16>, tensor<16xf16>)
// CHECK-SAME: hip.fusion_derived
// CHECK-NOT: hip.add
// CHECK: return %[[Y]]
func.func @in_place(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                    %z: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %ea = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x8x4x4xf16>) outs(%ea : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %eb = tensor.empty() : tensor<1x16x4x4xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x16x4x4xf16>) outs(%eb : tensor<1x16x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x16x4x4xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %ba = hip.constant {value = dense<1.0> : tensor<16xf16>} : tensor<16xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x16x1x1xf16>} : tensor<16x16x1x1xf16>
  %bb = hip.constant {value = dense<2.0> : tensor<16xf16>} : tensor<16xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa, %ba : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>, tensor<16xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb, %bb : tensor<1x16x4x4xf16>, tensor<16x16x1x1xf16>, tensor<16xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y : tensor<1x16x4x4xf16>
}

// -----

// CHECK-LABEL: func.func @sampled
// CHECK: %[[A:.*]] = hip.leaky_relu(%{{.*}}) ins(%arg1 :
// CHECK: %[[B:.*]] = hip.leaky_relu(%{{.*}}) ins(%arg2 :
// CHECK: %[[BS:.*]] = tensor.extract_slice %[[B]][0, 0, 0, 0] [1, 16, 4, 4] [1, 1, 2, 2] : tensor<1x16x7x7xf16> to tensor<1x16x4x4xf16>
// CHECK: %[[S0:.*]] = tensor.insert_slice %[[A]] into %{{.*}}[0, 0, 0, 0] [1, 8, 4, 4] [1, 1, 1, 1]
// CHECK: %[[S1:.*]] = tensor.insert_slice %[[BS]] into %[[S0]][0, 8, 0, 0] [1, 16, 4, 4] [1, 1, 1, 1]
// CHECK: hip.conv(%{{.*}}) ins(%[[S1]], %{{.*}} : tensor<1x24x4x4xf16>, tensor<16x24x1x1xf16>)
// CHECK-SAME: strides = [1, 1]
// CHECK-NOT: hip.add
func.func @sampled(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                   %z: tensor<1x16x7x7xf16>) -> tensor<1x16x4x4xf16> {
  %ea = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x8x4x4xf16>) outs(%ea : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %eb = tensor.empty() : tensor<1x16x7x7xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x16x7x7xf16>) outs(%eb : tensor<1x16x7x7xf16>) {alpha = 0.1 : f64} : tensor<1x16x7x7xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x16x1x1xf16>} : tensor<16x16x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x16x7x7xf16>, tensor<16x16x1x1xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [2, 2]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y : tensor<1x16x4x4xf16>
}

// -----

// CHECK-LABEL: func.func @other_readers
// CHECK: hip.conv
// CHECK-SAME: hip.fusion_derived
// CHECK-NOT: hip.add
func.func @other_readers(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                         %z: tensor<1x8x4x4xf16>) -> (tensor<1x16x4x4xf16>, tensor<1x8x4x4xf16>, tensor<1x8x4x4xf16>) {
  %ea = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x8x4x4xf16>) outs(%ea : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %eb = tensor.empty() : tensor<1x8x4x4xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x8x4x4xf16>) outs(%eb : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %er0 = tensor.empty() : tensor<1x8x4x4xf16>
  %r0 = hip.leaky_relu(%ctx) ins(%b : tensor<1x8x4x4xf16>) outs(%er0 : tensor<1x8x4x4xf16>) {alpha = 0.2 : f64} : tensor<1x8x4x4xf16>
  %er1 = tensor.empty() : tensor<1x8x4x4xf16>
  %r1 = hip.leaky_relu(%ctx) ins(%b : tensor<1x8x4x4xf16>) outs(%er1 : tensor<1x8x4x4xf16>) {alpha = 0.3 : f64} : tensor<1x8x4x4xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y, %r0, %r1 : tensor<1x16x4x4xf16>, tensor<1x8x4x4xf16>, tensor<1x8x4x4xf16>
}

// -----

// CHECK-LABEL: func.func @second_reader
// CHECK: hip.add
// CHECK-NOT: hip.fusion_derived
func.func @second_reader(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                         %z: tensor<1x8x4x4xf16>) -> (tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) {
  %ea = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x8x4x4xf16>) outs(%ea : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %eb = tensor.empty() : tensor<1x8x4x4xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x8x4x4xf16>) outs(%eb : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>
}

// -----

// CHECK-LABEL: func.func @kernel_mismatch
// CHECK: hip.add
// CHECK-NOT: hip.fusion_derived
func.func @kernel_mismatch(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                           %z: tensor<1x8x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %ea = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x8x4x4xf16>) outs(%ea : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %eb = tensor.empty() : tensor<1x8x4x4xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x8x4x4xf16>) outs(%eb : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x8x3x3xf16>} : tensor<16x8x3x3xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x8x4x4xf16>, tensor<16x8x3x3xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y : tensor<1x16x4x4xf16>
}

// -----

// CHECK-LABEL: func.func @derived
// CHECK: hip.conv
// CHECK: hip.conv
// CHECK: hip.add
func.func @derived(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                   %z: tensor<1x8x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %ea = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x8x4x4xf16>) outs(%ea : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %eb = tensor.empty() : tensor<1x8x4x4xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x8x4x4xf16>) outs(%eb : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, hip.fusion_derived, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y : tensor<1x16x4x4xf16>
}

// -----

// CHECK-LABEL: func.func @argument_input
// CHECK: hip.add
// CHECK-NOT: hip.fusion_derived
func.func @argument_input(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                          %b: tensor<1x8x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %ea = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x8x4x4xf16>) outs(%ea : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y : tensor<1x16x4x4xf16>
}

// -----

// CHECK-LABEL: func.func @concat_input
// CHECK: hip.add
// CHECK-NOT: hip.fusion_derived
func.func @concat_input(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
                        %z: tensor<1x8x4x4xf16>) -> (tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) {
  %ea = tensor.empty() : tensor<1x8x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x8x4x4xf16>) outs(%ea : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %eb = tensor.empty() : tensor<1x8x4x4xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x8x4x4xf16>) outs(%eb : tensor<1x8x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x8x4x4xf16>
  %ec = tensor.empty() : tensor<1x16x4x4xf16>
  %c0 = tensor.insert_slice %b into %ec[0, 0, 0, 0] [1, 8, 4, 4] [1, 1, 1, 1] : tensor<1x8x4x4xf16> into tensor<1x16x4x4xf16>
  %c1 = tensor.insert_slice %x into %c0[0, 8, 0, 0] [1, 8, 4, 4] [1, 1, 1, 1] : tensor<1x8x4x4xf16> into tensor<1x16x4x4xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x8x4x4xf16>, tensor<16x8x1x1xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y, %c1 : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>
}

// -----

// CHECK-LABEL: func.func @equal_stride
// CHECK-NOT: tensor.extract_slice
// CHECK: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x16x8x8xf16>, tensor<16x16x1x1xf16>)
// CHECK-SAME: strides = [2, 2]
// CHECK-NOT: hip.add
func.func @equal_stride(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>,
                        %z: tensor<1x8x8x8xf16>) -> tensor<1x16x4x4xf16> {
  %ea = tensor.empty() : tensor<1x8x8x8xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x8x8x8xf16>) outs(%ea : tensor<1x8x8x8xf16>) {alpha = 0.1 : f64} : tensor<1x8x8x8xf16>
  %eb = tensor.empty() : tensor<1x8x8x8xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x8x8x8xf16>) outs(%eb : tensor<1x8x8x8xf16>) {alpha = 0.1 : f64} : tensor<1x8x8x8xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x8x1x1xf16>} : tensor<16x8x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x8x8x8xf16>, tensor<16x8x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [2, 2]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x8x8x8xf16>, tensor<16x8x1x1xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [2, 2]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y : tensor<1x16x4x4xf16>
}

// -----

// CHECK-LABEL: func.func @offset_range
// CHECK: hip.add
// CHECK-NOT: hip.fusion_derived
func.func @offset_range(%ctx: !hip.context, %x: tensor<1x32768x256x256xf16>,
                        %z: tensor<1x32768x256x256xf16>) -> tensor<1x16x256x256xf16> {
  %ea = tensor.empty() : tensor<1x32768x256x256xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x32768x256x256xf16>) outs(%ea : tensor<1x32768x256x256xf16>) {alpha = 0.1 : f64} : tensor<1x32768x256x256xf16>
  %eb = tensor.empty() : tensor<1x32768x256x256xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x32768x256x256xf16>) outs(%eb : tensor<1x32768x256x256xf16>) {alpha = 0.1 : f64} : tensor<1x32768x256x256xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x32768x1x1xf16>} : tensor<16x32768x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x32768x1x1xf16>} : tensor<16x32768x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x256x256xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x32768x256x256xf16>, tensor<16x32768x1x1xf16>) outs(%e0 : tensor<1x16x256x256xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x256x256xf16>
  %e1 = tensor.empty() : tensor<1x16x256x256xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x32768x256x256xf16>, tensor<16x32768x1x1xf16>) outs(%e1 : tensor<1x16x256x256xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x256x256xf16>
  %e2 = tensor.empty() : tensor<1x16x256x256xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x256x256xf16>, tensor<1x16x256x256xf16>) outs(%e2 : tensor<1x16x256x256xf16>) -> tensor<1x16x256x256xf16>
  return %y : tensor<1x16x256x256xf16>
}

// -----

// CHECK-LABEL: func.func @odd_channels
// CHECK: hip.add
// CHECK-NOT: hip.fusion_derived
// ANY-LABEL: func.func @odd_channels
// ANY: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x57x4x4xf16>, tensor<16x57x1x1xf16>)
// ANY-NOT: hip.add
func.func @odd_channels(%ctx: !hip.context, %x: tensor<1x48x4x4xf16>,
                        %z: tensor<1x9x4x4xf16>) -> tensor<1x16x4x4xf16> {
  %ea = tensor.empty() : tensor<1x48x4x4xf16>
  %a = hip.leaky_relu(%ctx) ins(%x : tensor<1x48x4x4xf16>) outs(%ea : tensor<1x48x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x48x4x4xf16>
  %eb = tensor.empty() : tensor<1x9x4x4xf16>
  %b = hip.leaky_relu(%ctx) ins(%z : tensor<1x9x4x4xf16>) outs(%eb : tensor<1x9x4x4xf16>) {alpha = 0.1 : f64} : tensor<1x9x4x4xf16>
  %wa = hip.constant {value = dense<0.5> : tensor<16x48x1x1xf16>} : tensor<16x48x1x1xf16>
  %wb = hip.constant {value = dense<0.25> : tensor<16x9x1x1xf16>} : tensor<16x9x1x1xf16>
  %e0 = tensor.empty() : tensor<1x16x4x4xf16>
  %m = hip.conv(%ctx) ins(%a, %wa : tensor<1x48x4x4xf16>, tensor<16x48x1x1xf16>) outs(%e0 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e1 = tensor.empty() : tensor<1x16x4x4xf16>
  %s = hip.conv(%ctx) ins(%b, %wb : tensor<1x9x4x4xf16>, tensor<16x9x1x1xf16>) outs(%e1 : tensor<1x16x4x4xf16>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x16x4x4xf16>
  %e2 = tensor.empty() : tensor<1x16x4x4xf16>
  %y = hip.add(%ctx) ins(%m, %s : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) outs(%e2 : tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
  return %y : tensor<1x16x4x4xf16>
}

// -----

// Two sites read the same input. The first merge puts it into its concat;
// the second site is decided after that, and its copy guard then refuses:
// a tensor is written in place into one concat only.
// CHECK-LABEL: func.func @shared_input
// ANY-LABEL: func.func @shared_input
// CHECK: hip.conv(%{{.*}}) ins(%{{.*}} : tensor<1x32x16x16xf16>, tensor<16x32x1x1xf16>)
// CHECK-NOT: tensor<1x32x16x16xf16>, tensor<16x32x1x1xf16>
// CHECK: hip.add
func.func @shared_input(%ctx: !hip.context, %a: tensor<1x16x16x16xf16>, %b: tensor<1x16x16x16xf16>, %c: tensor<1x16x16x16xf16>) -> (tensor<1x16x16x16xf16>, tensor<1x16x16x16xf16>) {
  %w = hip.constant {value = dense<0.5> : tensor<16x16x1x1xf16>} : tensor<16x16x1x1xf16>
  %e_x = tensor.empty() : tensor<1x16x16x16xf16>
  %x = hip.leaky_relu(%ctx) ins(%a : tensor<1x16x16x16xf16>) outs(%e_x : tensor<1x16x16x16xf16>) {alpha = 0.1 : f64} : tensor<1x16x16x16xf16>
  %e_y = tensor.empty() : tensor<1x16x16x16xf16>
  %y = hip.leaky_relu(%ctx) ins(%b : tensor<1x16x16x16xf16>) outs(%e_y : tensor<1x16x16x16xf16>) {alpha = 0.1 : f64} : tensor<1x16x16x16xf16>
  %e_z = tensor.empty() : tensor<1x16x16x16xf16>
  %z = hip.leaky_relu(%ctx) ins(%c : tensor<1x16x16x16xf16>) outs(%e_z : tensor<1x16x16x16xf16>) {alpha = 0.1 : f64} : tensor<1x16x16x16xf16>
  %e_c1 = tensor.empty() : tensor<1x16x16x16xf16>
  %c1 = hip.conv(%ctx) ins(%x, %w : tensor<1x16x16x16xf16>, tensor<16x16x1x1xf16>) outs(%e_c1 : tensor<1x16x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x16xf16>
  %e_c2 = tensor.empty() : tensor<1x16x16x16xf16>
  %c2 = hip.conv(%ctx) ins(%y, %w : tensor<1x16x16x16xf16>, tensor<16x16x1x1xf16>) outs(%e_c2 : tensor<1x16x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x16xf16>
  %e_s1 = tensor.empty() : tensor<1x16x16x16xf16>
  %s1 = hip.add(%ctx) ins(%c1, %c2 : tensor<1x16x16x16xf16>, tensor<1x16x16x16xf16>) outs(%e_s1 : tensor<1x16x16x16xf16>) -> tensor<1x16x16x16xf16>
  %e_c3 = tensor.empty() : tensor<1x16x16x16xf16>
  %c3 = hip.conv(%ctx) ins(%x, %w : tensor<1x16x16x16xf16>, tensor<16x16x1x1xf16>) outs(%e_c3 : tensor<1x16x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x16xf16>
  %e_c4 = tensor.empty() : tensor<1x16x16x16xf16>
  %c4 = hip.conv(%ctx) ins(%z, %w : tensor<1x16x16x16xf16>, tensor<16x16x1x1xf16>) outs(%e_c4 : tensor<1x16x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x16xf16>
  %e_s2 = tensor.empty() : tensor<1x16x16x16xf16>
  %s2 = hip.add(%ctx) ins(%c3, %c4 : tensor<1x16x16x16xf16>, tensor<1x16x16x16xf16>) outs(%e_s2 : tensor<1x16x16x16xf16>) -> tensor<1x16x16x16xf16>
  return %s1, %s2 : tensor<1x16x16x16xf16>, tensor<1x16x16x16xf16>
}

// -----

// Weights the pass cannot read (a memory address): the site is left alone,
// and the log says so.
// CHECK-LABEL: func.func @unreadable_weights
// CHECK: hip.add
// CHECK-NOT: hip.fusion_derived
func.func @unreadable_weights(%ctx: !hip.context, %a: tensor<1x16x16x16xf16>, %b: tensor<1x16x16x16xf16>) -> tensor<1x16x16x16xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 512 : i64} : tensor<16x16x1x1xf16>
  %e_x = tensor.empty() : tensor<1x16x16x16xf16>
  %x = hip.leaky_relu(%ctx) ins(%a : tensor<1x16x16x16xf16>) outs(%e_x : tensor<1x16x16x16xf16>) {alpha = 0.1 : f64} : tensor<1x16x16x16xf16>
  %e_y = tensor.empty() : tensor<1x16x16x16xf16>
  %y = hip.leaky_relu(%ctx) ins(%b : tensor<1x16x16x16xf16>) outs(%e_y : tensor<1x16x16x16xf16>) {alpha = 0.1 : f64} : tensor<1x16x16x16xf16>
  %e_c1 = tensor.empty() : tensor<1x16x16x16xf16>
  %c1 = hip.conv(%ctx) ins(%x, %w : tensor<1x16x16x16xf16>, tensor<16x16x1x1xf16>) outs(%e_c1 : tensor<1x16x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x16xf16>
  %e_c2 = tensor.empty() : tensor<1x16x16x16xf16>
  %c2 = hip.conv(%ctx) ins(%y, %w : tensor<1x16x16x16xf16>, tensor<16x16x1x1xf16>) outs(%e_c2 : tensor<1x16x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x16xf16>
  %e_s1 = tensor.empty() : tensor<1x16x16x16xf16>
  %s1 = hip.add(%ctx) ins(%c1, %c2 : tensor<1x16x16x16xf16>, tensor<1x16x16x16xf16>) outs(%e_s1 : tensor<1x16x16x16xf16>) -> tensor<1x16x16x16xf16>
  return %s1 : tensor<1x16x16x16xf16>
}

// -----

// Two biases of 40000 are in the fp16 range, their sum is not: the merged
// conv would add inf to every output, so the site is left alone.
// CHECK-LABEL: func.func @bias_overflow
// CHECK: hip.add
// CHECK-NOT: hip.fusion_derived
func.func @bias_overflow(%ctx: !hip.context, %a: tensor<1x16x16x16xf16>, %b: tensor<1x16x16x16xf16>, %c: tensor<1x16x16x16xf16>) -> tensor<1x16x16x16xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<16x16x1x1xf16>} : tensor<16x16x1x1xf16>
  %bi = hip.constant {value = dense<40000.0> : tensor<16xf16>} : tensor<16xf16>
  %e_x = tensor.empty() : tensor<1x16x16x16xf16>
  %x = hip.leaky_relu(%ctx) ins(%a : tensor<1x16x16x16xf16>) outs(%e_x : tensor<1x16x16x16xf16>) {alpha = 0.1 : f64} : tensor<1x16x16x16xf16>
  %e_y = tensor.empty() : tensor<1x16x16x16xf16>
  %y = hip.leaky_relu(%ctx) ins(%b : tensor<1x16x16x16xf16>) outs(%e_y : tensor<1x16x16x16xf16>) {alpha = 0.1 : f64} : tensor<1x16x16x16xf16>
  %e_c1 = tensor.empty() : tensor<1x16x16x16xf16>
  %c1 = hip.conv(%ctx) ins(%x, %w, %bi : tensor<1x16x16x16xf16>, tensor<16x16x1x1xf16>, tensor<16xf16>) outs(%e_c1 : tensor<1x16x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x16xf16>
  %e_c2 = tensor.empty() : tensor<1x16x16x16xf16>
  %c2 = hip.conv(%ctx) ins(%y, %w, %bi : tensor<1x16x16x16xf16>, tensor<16x16x1x1xf16>, tensor<16xf16>) outs(%e_c2 : tensor<1x16x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x16xf16>
  %e_s1 = tensor.empty() : tensor<1x16x16x16xf16>
  %s1 = hip.add(%ctx) ins(%c1, %c2 : tensor<1x16x16x16xf16>, tensor<1x16x16x16xf16>) outs(%e_s1 : tensor<1x16x16x16xf16>) -> tensor<1x16x16x16xf16>
  return %s1 : tensor<1x16x16x16xf16>
}

// -----

// Two convs without output channels: nothing to merge, and the filters have
// no rows to put side by side. The site is left alone.
// CHECK-LABEL: func.func @no_output_channels
// CHECK-COUNT-2: hip.conv
// CHECK: hip.add
// CHECK-NOT: hip.fusion_derived
func.func @no_output_channels(%ctx: !hip.context, %a: tensor<1x16x16x16xf16>, %b: tensor<1x16x16x16xf16>) -> tensor<1x0x16x16xf16> {
  %w = hip.constant {value = dense<> : tensor<0x16x1x1xf16>} : tensor<0x16x1x1xf16>
  %e_x = tensor.empty() : tensor<1x16x16x16xf16>
  %x = hip.leaky_relu(%ctx) ins(%a : tensor<1x16x16x16xf16>) outs(%e_x : tensor<1x16x16x16xf16>) {alpha = 0.1 : f64} : tensor<1x16x16x16xf16>
  %e_y = tensor.empty() : tensor<1x16x16x16xf16>
  %y = hip.leaky_relu(%ctx) ins(%b : tensor<1x16x16x16xf16>) outs(%e_y : tensor<1x16x16x16xf16>) {alpha = 0.1 : f64} : tensor<1x16x16x16xf16>
  %e_c1 = tensor.empty() : tensor<1x0x16x16xf16>
  %c1 = hip.conv(%ctx) ins(%x, %w : tensor<1x16x16x16xf16>, tensor<0x16x1x1xf16>) outs(%e_c1 : tensor<1x0x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x0x16x16xf16>
  %e_c2 = tensor.empty() : tensor<1x0x16x16xf16>
  %c2 = hip.conv(%ctx) ins(%y, %w : tensor<1x16x16x16xf16>, tensor<0x16x1x1xf16>) outs(%e_c2 : tensor<1x0x16x16xf16>) {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x0x16x16xf16>
  %e_s1 = tensor.empty() : tensor<1x0x16x16xf16>
  %s1 = hip.add(%ctx) ins(%c1, %c2 : tensor<1x0x16x16xf16>, tensor<1x0x16x16xf16>) outs(%e_s1 : tensor<1x0x16x16xf16>) -> tensor<1x0x16x16xf16>
  return %s1 : tensor<1x0x16x16xf16>
}
