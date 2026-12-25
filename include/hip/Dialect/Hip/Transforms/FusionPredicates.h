/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- FusionPredicates.h - Ops and views a kernel fusion can absorb ------===//
//
// The part of the rocMLIR fusion rules that generic passes read too:
// hip-hoist-pointwise-over-upsample and hip-merge-sibling-matmuls. The rules
// that only the rocMLIR passes read are in
// lib/RocMlir/Transforms/RocMlirFusionPredicates.h.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_TRANSFORMS_FUSIONPREDICATES_H
#define HIP_DIALECT_TRANSFORMS_FUSIONPREDICATES_H

#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/STLExtras.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/TypeUtilities.h>

#include <optional>

namespace mlir::hip {

// A cast is fused only when every float it touches is f16, bf16, or f32.
// An f64 cast stays a HIP cast, so f64 pointwise ops after it are not pulled
// into the rocMLIR kernel either. rocMLIR's blockwise load rejects f64.
inline bool isRocMlirCastEndpoint(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  Type element = shaped ? shaped.getElementType() : type;
  if (!isa<FloatType>(element))
    return true;
  return element.isF16() || element.isBF16() || element.isF32();
}

// Elementwise ops HipToTosa lowers to TOSA elementwise ops, which rocMLIR
// fuses into the anchor's epilogue or prologue.
inline bool isFusablePointwise(Operation *op) {
  if (auto cast = dyn_cast_if_present<CastOp>(op))
    return llvm::all_of(cast->getOperandTypes(), isRocMlirCastEndpoint) &&
           llvm::all_of(cast->getResultTypes(), isRocMlirCastEndpoint);
  return isa_and_present<MulOp, AddOp, MinOp, MaxOp, SiluOp, SwishOp, SigmoidOp,
                         TanhOp, SoftplusOp, GeluOp, BiasGeluOp, FastGeluOp,
                         LeakyReluOp, PReluOp, ReciprocalOp, SqrtOp, DivOp,
                         EqualOp, AndOp, OrOp, NotOp, CosOp, ErfOp, SinOp,
                         CeilOp, RoundOp, AtanOp, FloorOp, ExpOp, LogOp, AbsOp,
                         NegOp, SubOp, LessOp, SignOp, ModOp, WhereOp>(op);
}

// View ops that rocMLIR folds into rock.transform maps instead of running as a
// copy. The legality is HipToTosa's own, so an absorbed view always lowers.
enum class ViewKind : unsigned {
  Transpose = 1u << 0,
  Reshape = 1u << 1,
  Slice = 1u << 2,
  Broadcast = 1u << 3,
};

inline std::optional<ViewKind> getFusableViewKind(Operation *op) {
  if (isa_and_present<TransposeOp>(op))
    return ViewKind::Transpose;
  if (isTosaLowerableReshape(op))
    return ViewKind::Reshape;
  if (auto slice = dyn_cast_if_present<tensor::ExtractSliceOp>(op);
      slice && isTosaLowerableSlice(slice))
    return ViewKind::Slice;
  if (auto expand = dyn_cast_if_present<ExpandOp>(op);
      expand && isTosaLowerableExpand(expand))
    return ViewKind::Broadcast;
  return std::nullopt;
}

// A float gemm with a few output columns and a long reduction has too few
// output tiles to fill the GPU; rocMLIR then splits the reduction across
// workgroups that atomically add partial sums (split-K). It offers split-K
// only when every epilogue op is linear and the result is a float type with
// atomic add, so such an anchor takes no quantize, clamp or other nonlinear
// epilogue op: one would cost it every split-K configuration.
inline constexpr int64_t kSplitKMaxColumns = 64;
inline constexpr int64_t kSplitKMinDepthPerColumn = 16;

// The epilogue ops that rocMLIR keeps under split-K, where each split applies
// them to its partial sum: an add or subtract, a negate, a float-to-float
// cast, and a multiply or divide that reads the kernel value once.
inline bool isSplitKEpilogueOp(Operation &op,
                               const DenseSet<Value> &fromKernel) {
  if (isa<AddOp, SubOp, NegOp>(op))
    return true;
  if (isa<MulOp, DivOp>(op))
    return llvm::count_if(op.getOperands(),
                          [&](Value v) { return fromKernel.contains(v); }) == 1;
  if (auto cast = dyn_cast<CastOp>(op))
    return isa<FloatType>(getElementTypeOrSelf(cast.getInput().getType())) &&
           isa<FloatType>(getElementTypeOrSelf(cast->getResult(0).getType()));
  return false;
}

} // namespace mlir::hip

#endif // HIP_DIALECT_TRANSFORMS_FUSIONPREDICATES_H
