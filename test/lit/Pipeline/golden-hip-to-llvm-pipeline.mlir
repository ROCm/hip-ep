// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// Pipeline test: the HIP-to-LLVM pipeline, pass by pass.
//
// Every variant ends with this pipeline: it lowers bufferized HIP IR to
// LLVM and generates the C interface.
// The test records the pipeline as built today and must keep passing
// unchanged while the way the pipeline is configured is refactored.
//===----------------------------------------------------------------------===//

// RUN: hip-mlir-opt --hip-to-llvm-pipeline --dump-pass-pipeline %s \
// RUN:   > %t.GOLDEN 2>&1 || true
// RUN: FileCheck --check-prefix=GOLDEN %s < %t.GOLDEN

// GOLDEN: Pass Manager with 9 passes:
// GOLDEN-NEXT: builtin.module(
// GOLDEN-NEXT:   func.func(
// GOLDEN-NEXT:     hip-relax-multi-dyn-expand-shape
// GOLDEN-NEXT:   ),
// GOLDEN-NEXT:   expand-strided-metadata,
// GOLDEN-NEXT:   lower-affine,
// GOLDEN-NEXT:   assign-op-state-slots,
// GOLDEN-NEXT:   generate-op-state-init,
// GOLDEN-NEXT:   convert-scf-to-cf{allow-pattern-rollback=true},
// GOLDEN-NEXT:   reconcile-unrealized-casts,
// GOLDEN-NEXT:   convert-hip-to-llvm{report-host-scalars=false},
// GOLDEN-NEXT:   generate-interface
// GOLDEN-NEXT: )

module {}
