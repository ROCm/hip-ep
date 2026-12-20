/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_DIALECT_TRANSFORMS_ROCMLIRFUSIONPREDICATES_H
#define HIP_DIALECT_TRANSFORMS_ROCMLIRFUSIONPREDICATES_H

#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/TypeUtilities.h>

#include <algorithm>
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

// Whether `value` is computed, through ops outside the kernel, from a chain
// op. Only ops between the anchor and the reader can be on such a path, so
// the walk stops at anything defined before the anchor.
inline bool dependsOnChain(Value value, Operation *anchor,
                           const SetVector<Operation *> &chain) {
  Block *block = anchor->getBlock();
  SmallVector<Value> worklist = {value};
  DenseSet<Operation *> visited;
  while (!worklist.empty()) {
    Operation *def = worklist.pop_back_val().getDefiningOp();
    if (def)
      def = block->findAncestorOpInBlock(*def);
    if (!def || def->isBeforeInBlock(anchor))
      continue;
    if (chain.contains(def))
      return true;
    if (!visited.insert(def).second)
      continue;
    // A region can read a chain value without passing it as an operand.
    def->walk([&](Operation *nested) {
      llvm::append_range(worklist, nested->getOperands());
    });
  }
  return false;
}

// A float convolution whose reduction (input channels of a group times the
// kernel window) is deep and whose output is small next to it is the conv
// counterpart of the gemm below: its kernel has few output tiles and usually
// wins with split-K, which rocMLIR offers only for a linear epilogue. A PRelu
// in its epilogue would cost it every split-K configuration, so the PRelu of
// such a convolution stays outside the kernel. The other nonlinear epilogue
// ops are not held to this: their kernels are tuned as they are fused today.
inline constexpr int64_t kConvSplitKMinDepth = 256;
inline constexpr int64_t kConvSplitKMaxOutputsPerDepth = 256;

inline bool keepsPReluOutOfEpilogue(Operation *anchor) {
  auto conv = dyn_cast_or_null<ConvOp>(anchor);
  if (!conv)
    return false;
  auto weights = dyn_cast<ShapedType>(conv.getWeights().getType());
  auto result = dyn_cast<ShapedType>(conv->getResult(0).getType());
  if (!weights || !weights.hasStaticShape() || weights.getRank() < 3 ||
      !result || !result.hasStaticShape() ||
      !isa<FloatType>(result.getElementType()))
    return false;
  int64_t depth = 1;
  for (int64_t extent : weights.getShape().drop_front())
    depth *= extent;
  int64_t group = std::max<int64_t>(static_cast<int64_t>(conv.getGroup()), 1);
  int64_t outputs = result.getNumElements() / group;
  return depth >= kConvSplitKMinDepth &&
         outputs <= kConvSplitKMaxOutputsPerDepth * depth;
}

// A float gemm with a few output columns and a long reduction has too few
// output tiles to fill the GPU; rocMLIR then splits the reduction across
// workgroups that atomically add partial sums (split-K). It offers split-K
// only when every epilogue op is linear and the result is a float type with
// atomic add, so such an anchor takes no quantize, clamp or other nonlinear
// epilogue op: one would cost it every split-K configuration.
inline constexpr int64_t kSplitKMaxColumns = 64;
inline constexpr int64_t kSplitKMinDepthPerColumn = 16;

inline bool reliesOnSplitK(Operation *anchor) {
  Value a;
  bool transA = false;
  if (auto matmul = dyn_cast<MatmulOp>(anchor)) {
    a = matmul.getA();
    transA = matmul.getTransA() != 0;
  } else if (auto gemm = dyn_cast<GemmOp>(anchor)) {
    a = gemm.getInputA();
    transA = gemm.getTransA() != 0;
  } else {
    return false;
  }
  auto aType = dyn_cast<ShapedType>(a.getType());
  auto result = dyn_cast<ShapedType>(anchor->getResult(0).getType());
  if (!aType || !aType.hasStaticShape() || aType.getRank() < 2 || !result ||
      !result.hasStaticShape() || !isa<FloatType>(result.getElementType()))
    return false;
  int64_t depth = aType.getDimSize(aType.getRank() - (transA ? 2 : 1));
  int64_t columns = result.getShape().back();
  return columns <= kSplitKMaxColumns &&
         depth >= kSplitKMinDepthPerColumn * columns;
}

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

// Whether hip-winograd-conv's gate admits an fp16 3x3 stride-1 pad-1 conv of
// this [N, inC, height, width] input and outC filters (WinogradConv.cpp), by
// the parameter set \p layoutParams names (ConvLayoutParams.h), with the
// channels-last layout on when \p layoutOn. The other eligibility checks of
// that pass are not part of the answer.
bool winogradGateAdmits(StringRef layoutParams, int64_t inC, int64_t outC,
                        int64_t height, int64_t width, bool layoutOn);

// Whether hip-winograd-conv, with these options, rewrites \p conv: the whole
// eligibility of that pass (layout checks, view reads, gate), not the gate
// alone. \p leaving: ops the caller is about to erase, which are then not
// counted as readers of the conv input.
bool winogradConvEligible(ConvOp conv, StringRef viewRead,
                          int64_t viewMinSpatial, StringRef layoutParams,
                          bool layoutOn, ArrayRef<Operation *> leaving = {});

// A static integer nearest upsample is a repeated read of the input: with
// asymmetric coordinates and floor rounding, output o copies input o / scale.
// round_prefer_floor matches that repeat only for scales 1 and 2, because a
// larger scale rounds some samples in the block to the next input pixel.
// rocMLIR convolution is 2D or 3D, and only spatial axes may grow. ResizeLayout
// rejects a resized N, and a resized C on a 5-D input, so a growth there must
// keep failing in hip.resize rather than start working through this view.
inline bool isNearestRepeatResize(ResizeOp resize) {
  if (!resize.getRuntimeScales().empty())
    return false;
  if (resize.getMode() != 0 || resize.getCoordTransform() != 1)
    return false;
  int64_t nearest = resize.getNearestMode();
  if (nearest != 0 && nearest != 2)
    return false;

  auto inType = dyn_cast<RankedTensorType>(resize.getInput().getType());
  auto outType = dyn_cast<RankedTensorType>(resize.getResult(0).getType());
  if (!inType || !outType || !inType.hasStaticShape() ||
      !outType.hasStaticShape() || inType.getRank() != outType.getRank())
    return false;
  if (inType.getRank() != 4 && inType.getRank() != 5)
    return false;

  bool grew = false;
  SmallVector<int64_t> ratios;
  ratios.reserve(inType.getRank());
  for (auto [axis, dims] :
       llvm::enumerate(llvm::zip(inType.getShape(), outType.getShape()))) {
    auto [inDim, outDim] = dims;
    if (inDim <= 0 || outDim < inDim || outDim % inDim != 0)
      return false;
    int64_t ratio = outDim / inDim;
    if (axis < 2 && ratio != 1)
      return false;
    if (ratio > 1)
      grew = true;
    if (nearest == 0 && ratio > 2)
      return false;
    ratios.push_back(ratio);
  }
  if (!grew)
    return false;

  // The runtime samples with the attribute scale, not out/in. A near-integer
  // value such as 2.0000004 for an 8 -> 16 resize still grows by 2, but
  // floor(o / scale) disagrees with the repeat view's o / 2, so reject it.
  if (ArrayAttr scales = resize.getScalesAttr()) {
    if (static_cast<int64_t>(scales.size()) != inType.getRank())
      return false;
    for (auto [attr, ratio] : llvm::zip(scales.getValue(), ratios)) {
      double scale = cast<FloatAttr>(attr).getValueAsDouble();
      if (scale != static_cast<double>(ratio))
        return false;
    }
  }
  return true;
}

} // namespace mlir::hip

#endif // HIP_DIALECT_TRANSFORMS_ROCMLIRFUSIONPREDICATES_H
