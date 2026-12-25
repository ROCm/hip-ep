// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The sibling merge of the rocMLIR flow does what hip-merge-sibling-matmuls,
// the generic pass it was copied from, does: the tests of that pass hold for
// it. A rule that only this pass has gets a test of its own.

// RUN: hip-mlir-opt %S/../Transforms/test_merge_sibling_matmuls.mlir --hip-rocmlir-merge-sibling-anchors=require-kernel-readers=false | FileCheck %S/../Transforms/test_merge_sibling_matmuls.mlir
// RUN: hip-mlir-opt %S/../Transforms/test_merge_sibling_matmuls.mlir --hip-rocmlir-merge-sibling-anchors="require-kernel-readers=false min-siblings=4" | FileCheck %S/../Transforms/test_merge_sibling_matmuls.mlir --check-prefix=MIN4
// RUN: hip-mlir-opt %S/../Transforms/test_merge_sibling_matmuls_gates.mlir --split-input-file --hip-rocmlir-merge-sibling-anchors | FileCheck %S/../Transforms/test_merge_sibling_matmuls_gates.mlir
// RUN: hip-mlir-opt %S/../Transforms/test_merge_sibling_matmuls_member_scale.mlir --split-input-file --hip-rocmlir-merge-sibling-anchors=require-kernel-readers=false | FileCheck %S/../Transforms/test_merge_sibling_matmuls_member_scale.mlir
