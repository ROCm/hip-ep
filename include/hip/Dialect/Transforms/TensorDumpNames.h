/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// ONNX names of the tensors a tensor dump records. The names are provenance
// hints: the ONNX output name a value came from. The dump says how sure it is
// through its provenance label, and an exact claim needs more than a name.

#ifndef HIP_DIALECT_TRANSFORMS_TENSORDUMPNAMES_H
#define HIP_DIALECT_TRANSFORMS_TENSORDUMPNAMES_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <string>
#include <utility>

namespace mlir {
class Operation;
class OpBuilder;
} // namespace mlir

namespace mlir::hip {

// hip.rocmlir dispatches carry one name array per operand list, in the same
// order as `ins` and `outs`. Written by the rocMLIR fusion and carried through
// the gemm-gemm merge, only when HIP_EP_TENSOR_DUMP_DIR is set.
inline constexpr llvm::StringRef kRmtDumpInputNames = "rmt.dump.input_names";
inline constexpr llvm::StringRef kRmtDumpInputSources =
    "rmt.dump.input_sources";
inline constexpr llvm::StringRef kRmtDumpOutputNames = "rmt.dump.output_names";
inline constexpr llvm::StringRef kRmtDumpOutputSources =
    "rmt.dump.output_sources";

// Per-result ONNX names of an op that replaced an ONNX op whose results it does
// not mirror one to one (optional outputs dropped, results reordered). One
// entry per result; an empty entry has no recorded name. Written during
// ONNX-to-HIP conversion, only when HIP_EP_TENSOR_DUMP_DIR is set.
inline constexpr llvm::StringRef kDumpResultNames = "dump.result_names";

// The ONNX name of `value` and how it was found. Returns {"UNKNOWN",
// "unresolved"} when nothing in the IR still names it.
std::pair<std::string, std::string> tensorSourceIdentity(Value value);

// Records the source identity of each input and result of a fresh rocMLIR
// dispatch. `inputs` and `results` are the values the dispatch replaces, and
// they must still be live. No-op unless the tensor dump is requested.
void recordRmtDumpNames(Operation *dispatch, ArrayRef<Value> inputs,
                        ArrayRef<Value> results);

// Records kDumpResultNames on `op`: result i takes the source identity of
// `replaced[i]`, the value it is about to replace. For fusions whose new op
// has several results and a single location. No-op unless the tensor dump is
// requested.
void recordResultNames(Operation *op, ArrayRef<Value> replaced);

// Name arrays for a gemm-gemm merge. The merged dispatch takes the first
// dispatch's inputs, then the second's inputs except `secondInputIndex` (the
// one the first result feeds). Its results are the second dispatch's. Leaves
// the attributes off when either source lacks them, so the dump falls back to
// tensorSourceIdentity instead of pairing names with the wrong operands.
void mergeRmtDumpNames(Operation *first, Operation *second,
                       unsigned secondInputIndex, Operation *merged);

} // namespace mlir::hip

#endif // HIP_DIALECT_TRANSFORMS_TENSORDUMPNAMES_H
