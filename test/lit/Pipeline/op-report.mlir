// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// HIPDNN_EP_DEBUG=1 prints what each source op became, from hip-mlir-opt, from
// the driver, and under a custom pipeline. Off, it prints nothing. Either way
// the compiled code is the same.

// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %s --onnx-to-hip-pipeline --hip-to-llvm-pipeline -o %t.on 2>&1 | FileCheck %s --strict-whitespace
// RUN: env HIPDNN_EP_DEBUG=0 hip-mlir-opt %s --onnx-to-hip-pipeline --hip-to-llvm-pipeline -o %t.off 2>&1 | FileCheck %s --check-prefix=OFF --allow-empty
// RUN: diff %t.on %t.off
// RUN: env HIPDNN_EP_DEBUG=1 hip-compiler %s -o %t.on.bc 2>&1 | FileCheck %s --strict-whitespace
// RUN: hip-compiler %s -o %t.off.bc 2>&1 | FileCheck %s --check-prefix=OFF
// RUN: diff %t.on.bc %t.off.bc
// RUN: env HIPDNN_EP_DEBUG=1 HIPDNN_EP_PIPELINE=onnx-to-hip-pipeline,hip-to-llvm-pipeline hip-compiler %s -o %t.custom.bc 2>&1 | FileCheck %s --strict-whitespace

// Stopped after the conversion there is no fusion to report.
// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONVERT

// OFF-NOT: hip-ep report

// A second conversion does not hide what was optimized after the first.
// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip --canonicalize --convert-onnx-to-hip -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWICE
// TWICE: -> 6 HIP ops after conversion -> 4 after optimization
// TWICE: MERGED OR REMOVED: 2 of 6 ops
// TWICE-NEXT: 2 Transpose{{$}}

// The printed locations are the same too.
// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip --mlir-print-debuginfo -o %t.loc.on
// RUN: env HIPDNN_EP_DEBUG=0 hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip --mlir-print-debuginfo -o %t.loc.off
// RUN: diff %t.loc.on %t.loc.off

// A graph of HIP ops has no op of a model to report.
// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %t.loc.off --canonicalize -o /dev/null 2>&1 | FileCheck %s --check-prefix=OFF --allow-empty

// The crash reproducer of a debug run can run again.
// RUN: env HIPDNN_EP_DEBUG=1 not hip-mlir-opt %s --convert-onnx-to-hip --convert-hip-to-llvm --mlir-pass-pipeline-crash-reproducer=%t.crash.mlir -o /dev/null
// RUN: not hip-mlir-opt %t.crash.mlir --run-reproducer -o /dev/null 2>&1 | FileCheck %s --check-prefix=CRASH
// CRASH-NOT: does not refer to a registered pass

// The two transposes cancel each other in the fusions.
// CHECK:      [hip-ep report] ONNX: 6 ops (4 types) -> 6 HIP ops after conversion -> 4 after optimization
// CHECK-NEXT:   SPLIT: 1 of 6 ops became several HIP ops each
// CHECK-NEXT:        1  Clip -> 2 HIP ops: 1 max + 1 min
// CHECK-NEXT:   ONE HIP OP: 2 of 6 ops became one HIP op each
// CHECK-NEXT:        2  Relu -> max
// CHECK-NEXT:   MERGED OR REMOVED: 2 of 6 ops have no HIP op left after optimization
// CHECK-NEXT:        2  Transpose{{$}}
// CHECK-NEXT:   NO HIP OP: 1 of 6 ops need no HIP op
// CHECK-NEXT:        1  Reshape{{$}}
// CHECK-NOT:  {{^  +[A-Z0-9]}}

// CONVERT: [hip-ep report] ONNX: 6 ops (4 types) -> 6 HIP ops{{$}}
// CONVERT: ONE HIP OP: 4 of 6 ops
// CONVERT: 2 Transpose -> transpose

module {
  func.func @main_graph(%x: tensor<2x4xf32> {onnx.name = "x"})
      -> (tensor<8xf32> {onnx.name = "y"}) {
    %low = "onnx.Constant"() {value = dense<-1.0> : tensor<f32>} : () -> tensor<f32>
    %high = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %shape = "onnx.Constant"() {value = dense<8> : tensor<1xi64>} : () -> tensor<1xi64>
    %0 = "onnx.Relu"(%x) : (tensor<2x4xf32>) -> tensor<2x4xf32>
    %1 = "onnx.Transpose"(%0) {perm = [1, 0]} : (tensor<2x4xf32>) -> tensor<4x2xf32>
    %2 = "onnx.Transpose"(%1) {perm = [1, 0]} : (tensor<4x2xf32>) -> tensor<2x4xf32>
    %3 = "onnx.Clip"(%2, %low, %high) : (tensor<2x4xf32>, tensor<f32>, tensor<f32>) -> tensor<2x4xf32>
    %4 = "onnx.Relu"(%3) : (tensor<2x4xf32>) -> tensor<2x4xf32>
    %5 = "onnx.Reshape"(%4, %shape) : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<8xf32>
    return %5 : tensor<8xf32>
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}
