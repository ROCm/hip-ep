// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s --implicit-check-not="llvm.call @wrap_concat" --implicit-check-not="llvm.call @wrap_transpose"

// Two independently materialized inputs. The transpose result feeds another
// operator; that operator still receives a dense tensor.
// CHECK-LABEL: llvm.func private @main_graph_internal
// CHECK-COUNT-2: llvm.call @memrefCopy
// CHECK-NOT: llvm.call @memrefCopy
// CHECK: llvm.return
!a = tensor<2x33x4x16xf16>
!b = tensor<2x7x4x16xf16>
!cat = tensor<2x40x4x16xf16>
!out = tensor<2x4x40x16xf16>
module {
  func.func @main_graph(%x: !a, %y: !b) -> !out {
    %a = "onnx.Relu"(%x) : (!a) -> !a
    %b = "onnx.Relu"(%y) : (!b) -> !b
    %c = "onnx.Concat"(%a, %b) {axis = 1 : si64} : (!a, !b) -> !cat
    %t = "onnx.Transpose"(%c) {perm = [0, 2, 1, 3]} : (!cat) -> !out
    %r = "onnx.Relu"(%t) : (!out) -> !out
    return %r : !out
  }
}
