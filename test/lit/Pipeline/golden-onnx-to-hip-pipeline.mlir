// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// Pipeline test: the ONNX-to-HIP pipeline, pass by pass.
//
// These are the passes the compiler driver runs, in this order, for every
// graph outside the hipsr and rocMLIR variants. The test records the
// pipeline as built today and must keep passing unchanged while the way
// the pipeline is configured is refactored.
//
// --dump-pass-pipeline prints what would run, so an empty module and no
// GPU are enough. One-shot-bufferize is checked only for the option the
// escape hatch switches (copy-before-write); MLIR's own defaults are not
// ours to pin.
//
// The escape hatch HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE changes exactly
// one pass, and any non-empty value switches it on, including "0".
//===----------------------------------------------------------------------===//

// RUN: hip-mlir-opt --onnx-to-hip-pipeline --dump-pass-pipeline %s \
// RUN:   > %t.DEFAULT 2>&1 || true
// RUN: FileCheck --check-prefix=DEFAULT %s < %t.DEFAULT
// RUN: env HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE=1 hip-mlir-opt --onnx-to-hip-pipeline --dump-pass-pipeline %s \
// RUN:   > %t.HATCH 2>&1 || true
// RUN: FileCheck --check-prefix=HATCH %s < %t.HATCH
// RUN: env HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE=0 hip-mlir-opt --onnx-to-hip-pipeline --dump-pass-pipeline %s \
// RUN:   > %t.ZERO 2>&1 || true
// RUN: FileCheck --check-prefix=ZERO %s < %t.ZERO

// DEFAULT: Pass Manager with 42 passes:
// DEFAULT-NEXT: builtin.module(
// DEFAULT-NEXT:   simplify-onnx,
// DEFAULT-NEXT:   hip-add-context-arg,
// DEFAULT-NEXT:   onnx-loop-outline,
// DEFAULT-NEXT:   onnx-scan-outline,
// DEFAULT-NEXT:   onnx-if-outline,
// DEFAULT-NEXT:   hip-infer-loop-body-shapes,
// DEFAULT-NEXT:   convert-onnx-to-hip,
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-fold-batchnorm
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-decompose-conv-transpose
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-fold-constant-extracts
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   hip-infer-shapes,
// DEFAULT-NEXT:   hip-fusion-transform,
// DEFAULT-NEXT:   hip-externalize-constants{externalize-min-num-elements=0 externalize-output-dir= skip-constant-data=false},
// DEFAULT-NEXT:   canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// DEFAULT-NEXT:   cse,
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-split-duplicate-dps-inits
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-resolve-tensor-dims
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   unknown<`anonymous-namespace'::VerifyNoConstantCarriersPass>,
// DEFAULT-NEXT: {{ *}}one-shot-bufferize{{.*}}copy-before-write=false{{.*}}
// DEFAULT-NEXT:   hip-loop-body-to-out-params,
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-use-output-allocator
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-fix-loop-accumulator-offset
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   lower-affine,
// DEFAULT-NEXT:   cse,
// DEFAULT-NEXT:   canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     convert-linalg-to-loops
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   hip-materialize-host-scalars,
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-forward-concat-slots
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-optimize-memrefs
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-promote-strided-operands
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-resolve-memref-dims
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     cse
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true}
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-hoist-alloc-size-arith
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-pool-allocs{alignment=256 emit-fragmentation-report=false lifetime-only=true}
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   convert-bufferization-to-memref,
// DEFAULT-NEXT:   cse,
// DEFAULT-NEXT:   canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// DEFAULT-NEXT:   func.func(
// DEFAULT-NEXT:     hip-lower-allocs
// DEFAULT-NEXT:   ),
// DEFAULT-NEXT:   hip-resolve-extern-constants,
// DEFAULT-NEXT:   cse,
// DEFAULT-NEXT:   canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true}
// DEFAULT-NEXT: )

// HATCH: Pass Manager with 42 passes:
// HATCH: {{ *}}one-shot-bufferize{{.*}}copy-before-write=true{{.*}}

// ZERO: Pass Manager with 42 passes:
// ZERO: {{ *}}one-shot-bufferize{{.*}}copy-before-write=true{{.*}}

module {}
