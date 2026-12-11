// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-fold-extract-slices --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-fold-extract-slices --verify-each -o %t.again
// RUN: diff %t %t.again

// hip-fold-extract-slices reads a tensor.extract_slice of a tensor.insert_slice
// chain from the value it reads (lib/Dialect/Hip/Transforms/FoldExtractSlices.cpp).
// Each KEEP case below differs from a resolved one in the single fact that
// leaves the slice reading more than one value, or the walk without a static
// answer.

// The slice is the part inserted second of three. Nothing else reads the
// chain, so it goes with the slice.
// CHECK-LABEL: func.func @middle_part
// CHECK-SAME: (%[[A:[^:, ]+]]: tensor<2x8xf32>, %[[B:[^:, ]+]]: tensor<2x16xf32>, %[[C:[^:, ]+]]: tensor<2x8xf32>)
// CHECK-NOT: tensor.empty
// CHECK-NOT: tensor.insert_slice
// CHECK-NOT: tensor.extract_slice
// CHECK: return %[[B]]
func.func @middle_part(%a: tensor<2x8xf32>, %b: tensor<2x16xf32>,
    %c: tensor<2x8xf32>) -> tensor<2x16xf32> {
  %e = tensor.empty() : tensor<2x32xf32>
  %t0 = tensor.insert_slice %a into %e[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x32xf32>
  %t1 = tensor.insert_slice %b into %t0[0, 8] [2, 16] [1, 1] : tensor<2x16xf32> into tensor<2x32xf32>
  %t2 = tensor.insert_slice %c into %t1[0, 24] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x32xf32>
  %s = tensor.extract_slice %t2[0, 8] [2, 16] [1, 1] : tensor<2x32xf32> to tensor<2x16xf32>
  return %s : tensor<2x16xf32>
}

// The chain is built in a block laid out after the block that reads it back
// (control flows entry, producer, consumer). Resolving the read erases the
// chain and the slice %a that fed it, which the walk reaches only later; the
// walk skips it.
// CHECK-LABEL: func.func @producer_block_laid_out_later
// CHECK-SAME: (%[[X:[^:, ]+]]: tensor<2x16xf32>, %[[B:[^:, ]+]]: tensor<2x16xf32>)
// CHECK-NEXT: cf.br ^bb2
// CHECK-NEXT: ^bb1:
// CHECK-NEXT: return %[[B]]
// CHECK-NEXT: ^bb2:
// CHECK-NEXT: cf.br ^bb1
func.func @producer_block_laid_out_later(%x: tensor<2x16xf32>,
    %b: tensor<2x16xf32>) -> tensor<2x16xf32> {
  cf.br ^producer
^consumer:
  %s = tensor.extract_slice %t1[0, 16] [2, 16] [1, 1] : tensor<2x32xf32> to tensor<2x16xf32>
  return %s : tensor<2x16xf32>
^producer:
  %a = tensor.extract_slice %x[0, 0] [2, 8] [1, 1] : tensor<2x16xf32> to tensor<2x8xf32>
  %e = tensor.empty() : tensor<2x32xf32>
  %t0 = tensor.insert_slice %a into %e[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x32xf32>
  %t1 = tensor.insert_slice %b into %t0[0, 16] [2, 16] [1, 1] : tensor<2x16xf32> into tensor<2x32xf32>
  cf.br ^consumer
}

// Every part is read back. The chain has another reader and stays for it.
// CHECK-LABEL: func.func @every_part_chain_kept
// CHECK-SAME: (%[[A:[^:, ]+]]: tensor<2x8xf32>, %[[B:[^:, ]+]]: tensor<2x16xf32>, %[[C:[^:, ]+]]: tensor<2x8xf32>)
// CHECK: %[[T2:.*]] = tensor.insert_slice %[[C]] into
// CHECK-NOT: tensor.extract_slice
// CHECK: return %[[A]], %[[B]], %[[C]], %[[T2]]
func.func @every_part_chain_kept(%a: tensor<2x8xf32>, %b: tensor<2x16xf32>,
    %c: tensor<2x8xf32>)
    -> (tensor<2x8xf32>, tensor<2x16xf32>, tensor<2x8xf32>, tensor<2x32xf32>) {
  %e = tensor.empty() : tensor<2x32xf32>
  %t0 = tensor.insert_slice %a into %e[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x32xf32>
  %t1 = tensor.insert_slice %b into %t0[0, 8] [2, 16] [1, 1] : tensor<2x16xf32> into tensor<2x32xf32>
  %t2 = tensor.insert_slice %c into %t1[0, 24] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x32xf32>
  %s0 = tensor.extract_slice %t2[0, 0] [2, 8] [1, 1] : tensor<2x32xf32> to tensor<2x8xf32>
  %s1 = tensor.extract_slice %t2[0, 8] [2, 16] [1, 1] : tensor<2x32xf32> to tensor<2x16xf32>
  %s2 = tensor.extract_slice %t2[0, 24] [2, 8] [1, 1] : tensor<2x32xf32> to tensor<2x8xf32>
  return %s0, %s1, %s2, %t2 : tensor<2x8xf32>, tensor<2x16xf32>, tensor<2x8xf32>, tensor<2x32xf32>
}

// The slice lies inside one part: columns 12..15 of the chain are columns
// 4..7 of %b.
// CHECK-LABEL: func.func @inside_one_part
// CHECK-SAME: (%{{[^:, ]+}}: tensor<2x8xf32>, %[[B:[^:, ]+]]: tensor<2x16xf32>)
// CHECK-NOT: tensor.insert_slice
// CHECK: %[[S:.*]] = tensor.extract_slice %[[B]][0, 4] [2, 4] [1, 1] : tensor<2x16xf32> to tensor<2x4xf32>
// CHECK: return %[[S]]
func.func @inside_one_part(%a: tensor<2x8xf32>, %b: tensor<2x16xf32>)
    -> tensor<2x4xf32> {
  %e = tensor.empty() : tensor<2x24xf32>
  %t0 = tensor.insert_slice %a into %e[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x24xf32>
  %t1 = tensor.insert_slice %b into %t0[0, 8] [2, 16] [1, 1] : tensor<2x16xf32> into tensor<2x24xf32>
  %s = tensor.extract_slice %t1[0, 12] [2, 4] [1, 1] : tensor<2x24xf32> to tensor<2x4xf32>
  return %s : tensor<2x4xf32>
}

// A part that is itself assembled: the walk continues into it. Rows 2..3 of
// the outer chain are %inner, whose columns 4..7 are %q.
// CHECK-LABEL: func.func @part_of_a_part
// CHECK-SAME: (%{{[^:, ]+}}: tensor<2x8xf32>, %{{[^:, ]+}}: tensor<2x4xf32>, %[[Q:[^:, ]+]]: tensor<2x4xf32>)
// CHECK-NOT: tensor.empty
// CHECK-NOT: tensor.insert_slice
// CHECK-NOT: tensor.extract_slice
// CHECK: return %[[Q]]
func.func @part_of_a_part(%a: tensor<2x8xf32>, %p: tensor<2x4xf32>,
    %q: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %e0 = tensor.empty() : tensor<2x8xf32>
  %i0 = tensor.insert_slice %p into %e0[0, 0] [2, 4] [1, 1] : tensor<2x4xf32> into tensor<2x8xf32>
  %inner = tensor.insert_slice %q into %i0[0, 4] [2, 4] [1, 1] : tensor<2x4xf32> into tensor<2x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %t0 = tensor.insert_slice %a into %e1[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<4x8xf32>
  %t1 = tensor.insert_slice %inner into %t0[2, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<4x8xf32>
  %s = tensor.extract_slice %t1[2, 4] [2, 4] [1, 1] : tensor<4x8xf32> to tensor<2x4xf32>
  return %s : tensor<2x4xf32>
}

// The insert_slice did not write what the slice reads, so the slice reads the
// tensor that was written into.
// CHECK-LABEL: func.func @untouched_by_insert
// CHECK-SAME: (%[[T:[^:, ]+]]: tensor<2x32xf32>, %{{[^:, ]+}}: tensor<2x8xf32>)
// CHECK-NOT: tensor.insert_slice
// CHECK: %[[S:.*]] = tensor.extract_slice %[[T]][0, 16] [2, 8] [1, 1] : tensor<2x32xf32> to tensor<2x8xf32>
// CHECK: return %[[S]]
func.func @untouched_by_insert(%t: tensor<2x32xf32>, %a: tensor<2x8xf32>)
    -> tensor<2x8xf32> {
  %t0 = tensor.insert_slice %a into %t[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x32xf32>
  %s = tensor.extract_slice %t0[0, 16] [2, 8] [1, 1] : tensor<2x32xf32> to tensor<2x8xf32>
  return %s : tensor<2x8xf32>
}

// KEEP: columns 4..11 are the end of %a and the start of %b.
// CHECK-LABEL: func.func @spans_two_parts
// CHECK: %[[T1:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[0, 8] [2, 16] [1, 1]
// CHECK: tensor.extract_slice %[[T1]][0, 4] [2, 8] [1, 1]
func.func @spans_two_parts(%a: tensor<2x8xf32>, %b: tensor<2x16xf32>)
    -> tensor<2x8xf32> {
  %e = tensor.empty() : tensor<2x24xf32>
  %t0 = tensor.insert_slice %a into %e[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x24xf32>
  %t1 = tensor.insert_slice %b into %t0[0, 8] [2, 16] [1, 1] : tensor<2x16xf32> into tensor<2x24xf32>
  %s = tensor.extract_slice %t1[0, 4] [2, 8] [1, 1] : tensor<2x24xf32> to tensor<2x8xf32>
  return %s : tensor<2x8xf32>
}

// KEEP: every second column, which is not a slice of one part as written.
// CHECK-LABEL: func.func @strided_slice
// CHECK: %[[T1:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[0, 8] [2, 16] [1, 1]
// CHECK: tensor.extract_slice %[[T1]][0, 8] [2, 8] [1, 2]
func.func @strided_slice(%a: tensor<2x8xf32>, %b: tensor<2x16xf32>)
    -> tensor<2x8xf32> {
  %e = tensor.empty() : tensor<2x24xf32>
  %t0 = tensor.insert_slice %a into %e[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x24xf32>
  %t1 = tensor.insert_slice %b into %t0[0, 8] [2, 16] [1, 1] : tensor<2x16xf32> into tensor<2x24xf32>
  %s = tensor.extract_slice %t1[0, 8] [2, 8] [1, 2] : tensor<2x24xf32> to tensor<2x8xf32>
  return %s : tensor<2x8xf32>
}

// KEEP: where the slice starts is known only at run time.
// CHECK-LABEL: func.func @runtime_slice_offset
// CHECK: %[[T1:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[0, 8] [2, 16] [1, 1]
// CHECK: tensor.extract_slice %[[T1]][0, %{{.*}}] [2, 16] [1, 1]
func.func @runtime_slice_offset(%a: tensor<2x8xf32>, %b: tensor<2x16xf32>,
    %at: index) -> tensor<2x16xf32> {
  %e = tensor.empty() : tensor<2x24xf32>
  %t0 = tensor.insert_slice %a into %e[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x24xf32>
  %t1 = tensor.insert_slice %b into %t0[0, 8] [2, 16] [1, 1] : tensor<2x16xf32> into tensor<2x24xf32>
  %s = tensor.extract_slice %t1[0, %at] [2, 16] [1, 1] : tensor<2x24xf32> to tensor<2x16xf32>
  return %s : tensor<2x16xf32>
}

// KEEP: where %b was written is known only at run time, so it may or may not
// cover the columns the slice reads.
// CHECK-LABEL: func.func @runtime_insert_offset
// CHECK: %[[T1:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[0, %{{.*}}] [2, 16] [1, 1]
// CHECK: tensor.extract_slice %[[T1]][0, 0] [2, 8] [1, 1]
func.func @runtime_insert_offset(%a: tensor<2x8xf32>, %b: tensor<2x16xf32>,
    %at: index) -> tensor<2x8xf32> {
  %e = tensor.empty() : tensor<2x24xf32>
  %t0 = tensor.insert_slice %a into %e[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x24xf32>
  %t1 = tensor.insert_slice %b into %t0[0, %at] [2, 16] [1, 1] : tensor<2x16xf32> into tensor<2x24xf32>
  %s = tensor.extract_slice %t1[0, 0] [2, 8] [1, 1] : tensor<2x24xf32> to tensor<2x8xf32>
  return %s : tensor<2x8xf32>
}

// KEEP: the slice drops a dimension, so it does not have the type of the part.
// CHECK-LABEL: func.func @rank_reducing_slice
// CHECK: %[[T1:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[1, 0] [1, 16] [1, 1]
// CHECK: tensor.extract_slice %[[T1]][1, 0] [1, 16] [1, 1] : tensor<2x16xf32> to tensor<16xf32>
func.func @rank_reducing_slice(%a: tensor<1x16xf32>, %b: tensor<1x16xf32>)
    -> tensor<16xf32> {
  %e = tensor.empty() : tensor<2x16xf32>
  %t0 = tensor.insert_slice %a into %e[0, 0] [1, 16] [1, 1] : tensor<1x16xf32> into tensor<2x16xf32>
  %t1 = tensor.insert_slice %b into %t0[1, 0] [1, 16] [1, 1] : tensor<1x16xf32> into tensor<2x16xf32>
  %s = tensor.extract_slice %t1[1, 0] [1, 16] [1, 1] : tensor<2x16xf32> to tensor<16xf32>
  return %s : tensor<16xf32>
}

// KEEP: an empty slice reads no part.
// CHECK-LABEL: func.func @empty_slice
// CHECK: %[[T1:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[0, 8] [2, 16] [1, 1]
// CHECK: tensor.extract_slice %[[T1]][0, 8] [2, 0] [1, 1]
func.func @empty_slice(%a: tensor<2x8xf32>, %b: tensor<2x16xf32>)
    -> tensor<2x0xf32> {
  %e = tensor.empty() : tensor<2x24xf32>
  %t0 = tensor.insert_slice %a into %e[0, 0] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<2x24xf32>
  %t1 = tensor.insert_slice %b into %t0[0, 8] [2, 16] [1, 1] : tensor<2x16xf32> into tensor<2x24xf32>
  %s = tensor.extract_slice %t1[0, 8] [2, 0] [1, 1] : tensor<2x24xf32> to tensor<2x0xf32>
  return %s : tensor<2x0xf32>
}

// KEEP: the slice does not read an assembled tensor.
// CHECK-LABEL: func.func @slice_of_argument
// CHECK-SAME: (%[[T:[^:, ]+]]: tensor<2x24xf32>)
// CHECK: tensor.extract_slice %[[T]][0, 8] [2, 16] [1, 1]
func.func @slice_of_argument(%t: tensor<2x24xf32>) -> tensor<2x16xf32> {
  %s = tensor.extract_slice %t[0, 8] [2, 16] [1, 1] : tensor<2x24xf32> to tensor<2x16xf32>
  return %s : tensor<2x16xf32>
}
