// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: split-file %s %t
// RUN: cat %t/rank4 %t/rms | hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s --check-prefix=VIEW4
// RUN: cat %t/rank2 %t/rms | hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s --check-prefix=VIEW2
// RUN: cat %t/rank4 %t/rms | hip-mlir-opt --hipdnn-pipeline | FileCheck %s --check-prefix=LLVM
// RUN: cat %t/per_batch %t/rms | hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/unknown_batch %t/rms | hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/non_last %t/rms | hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/too_many_dims %t/rms | hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/wrong_dtype %t/rms | hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS

// VIEW4-LABEL: func.func @main_graph(
// VIEW4-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<2x3x64x64xf16>, %[[G:[a-zA-Z0-9_]+]]: tensor<1x1x1x64xf16>
// VIEW4: %[[V:.*]] = tensor.collapse_shape %[[G]] {{\[\[0, 1, 2, 3\]\]}} : tensor<1x1x1x64xf16> into tensor<64xf16>
// VIEW4: hip.rounded_rms_norm({{.*}}) ins(%[[X]], %[[V]]
// VIEW2: %[[V:.*]] = tensor.collapse_shape {{.*}} {{\[\[0, 1\]\]}} : tensor<1x64xf16> into tensor<64xf16>
// VIEW2: hip.rounded_rms_norm({{.*}}) ins({{.*}}, %[[V]]
// LLVM-LABEL: llvm.func private @main_graph_internal(
// LLVM-NOT: {{llvm\.call @(wrap_|.*[Cc]opy)|llvm\.intr\.mem(cpy|move)}}
// LLVM: llvm.call @wrap_rounded_rms_norm({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> i32
// LLVM-NOT: {{llvm\.call @(wrap_|.*[Cc]opy)|llvm\.intr\.mem(cpy|move)}}
// LLVM: llvm.return
// MISS-LABEL: func.func @main_graph(
// MISS-NOT: hip.rounded_rms_norm
// MISS: hip.mul
// MISS-NOT: hip.rounded_rms_norm
// MISS: return

//--- rank4
!g = tensor<1x1x1x64xf16>
!y = tensor<2x3x64x64xf16>
//--- rank2
!g = tensor<1x64xf16>
!y = tensor<2x3x64x64xf16>
//--- per_batch
!g = tensor<2x1x1x64xf16>
!y = tensor<2x3x64x64xf16>
//--- unknown_batch
!g = tensor<?x1x1x64xf16>
!y = tensor<2x3x64x64xf16>
//--- non_last
!g = tensor<64x1xf16>
!y = tensor<2x3x64x64xf16>
//--- too_many_dims
!g = tensor<1x1x1x1x64xf16>
!y = tensor<1x2x3x64x64xf16>
//--- wrong_dtype
!g = tensor<1x1x1x64xf32>
!y = tensor<2x3x64x64xf16>
//--- rms
!h = tensor<2x3x64x64xf16>
!w = tensor<2x3x64x64xf32>
!r = tensor<2x3x64x1xf32>
func.func @main_graph(%x: !h, %gain: !g) -> !y {
  %eps = "onnx.Constant"() {value = dense<1.0e-6> : tensor<f32>} : () -> tensor<f32>
  %a = "onnx.Cast"(%x) {to = f32} : (!h) -> !w
  %p = "onnx.Mul"(%a, %a) : (!w, !w) -> !w
  %m = "onnx.ReduceMean"(%p) {axes = [-1]} : (!w) -> !r
  %e = "onnx.Add"(%m, %eps) : (!r, tensor<f32>) -> !r
  %s = "onnx.Sqrt"(%e) : (!r) -> !r
  %n = "onnx.Div"(%a, %s) : (!w, !r) -> !w
  %h = "onnx.Cast"(%n) {to = f16} : (!w) -> !h
  %y = "onnx.Mul"(%h, %gain) : (!h, !g) -> !y
  return %y : !y
}
