// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// Pipeline test: the hipsr pipeline, pass by pass.
//
// The hipsr variant replaces the ONNX-to-HIP pipeline when
// HIPDNN_EP_HIPSR is set.
// The test records the pipeline as built today and must keep passing
// unchanged while the way the pipeline is configured is refactored.
//===----------------------------------------------------------------------===//

// RUN: hip-mlir-opt --hipsr-pipeline --dump-pass-pipeline %s \
// RUN:   > %t.GOLDEN 2>&1 || true
// RUN: FileCheck --check-prefix=GOLDEN %s < %t.GOLDEN

// GOLDEN: Pass Manager with 34 passes:
// GOLDEN-NEXT: builtin.module(
// GOLDEN-NEXT:   hipsr-add-context-arg,
// GOLDEN-NEXT:   convert-onnx-to-hipsr,
// GOLDEN-NEXT:   func.func(
// GOLDEN-NEXT:     hipsr-populate-shape-region
// GOLDEN-NEXT:   ),
// GOLDEN-NEXT:   func.func(
// GOLDEN-NEXT:     hipsr-partition-pool-domains{emit-analysis-report=false}
// GOLDEN-NEXT:   ),
// GOLDEN-NEXT:   hipsr-materialize-init-tensors,
// GOLDEN-NEXT:   func.func(
// GOLDEN-NEXT:     remove-shape-constraints
// GOLDEN-NEXT:   ),
// GOLDEN-NEXT:   func.func(
// GOLDEN-NEXT:     hipsr-convert-shape-to-extent
// GOLDEN-NEXT:   ),
// GOLDEN-NEXT:   func.func(
// GOLDEN-NEXT:     shape-to-shape-lowering
// GOLDEN-NEXT:   ),
// GOLDEN-NEXT:   convert-shape-to-std,
// GOLDEN-NEXT: {{ *}}one-shot-bufferize{{.*}}copy-before-write=false{{.*}}
// GOLDEN-NEXT:   func.func(
// GOLDEN-NEXT:     convert-linalg-to-loops
// GOLDEN-NEXT:   ),
// GOLDEN-NEXT:   func.func(
// GOLDEN-NEXT:     hipsr-use-output-allocator
// GOLDEN-NEXT:   ),
// GOLDEN-NEXT:   hipsr-pool-alloc{emit-pool-report=false},
// GOLDEN-NEXT:   hipsr-inline-regions,
// GOLDEN-NEXT:   expand-realloc{emit-deallocs=false},
// GOLDEN-NEXT:   canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// GOLDEN-NEXT:   ownership-based-buffer-deallocation{private-function-dynamic-ownership=false},
// GOLDEN-NEXT:   canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// GOLDEN-NEXT:   buffer-deallocation-simplification,
// GOLDEN-NEXT:   bufferization-lower-deallocations,
// GOLDEN-NEXT:   cse,
// GOLDEN-NEXT:   canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true},
// GOLDEN-NEXT:   func.func(
// GOLDEN-NEXT:     optimize-allocation-liveness
// GOLDEN-NEXT:   ),
// GOLDEN-NEXT:   hipsr-externalize-constants{constants-file=constants.bin},
// GOLDEN-NEXT:   assign-op-state-slots,
// GOLDEN-NEXT:   generate-op-state-init,
// GOLDEN-NEXT:   expand-strided-metadata,
// GOLDEN-NEXT:   lower-affine,
// GOLDEN-NEXT:   convert-scf-to-cf{allow-pattern-rollback=true},
// GOLDEN-NEXT:   reconcile-unrealized-casts,
// GOLDEN-NEXT:   hipsr-record-graph-io,
// GOLDEN-NEXT:   convert-to-llvm{allow-pattern-rollback=true dynamic=false },
// GOLDEN-NEXT:   hipsr-main-graph-abi,
// GOLDEN-NEXT:   generate-interface
// GOLDEN-NEXT: )

module {}
