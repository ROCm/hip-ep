/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Rewrites that offer main_graph to the rocMLIR anchor fusion in a form it can
// take. The pass runs after hip-fuse-rocmlir-elementwise, so a pattern can
// tell a pointwise reader that will run in a rocMLIR kernel, inside a
// hip.rocmlir_elementwise module, from one that stays a HIP op.
//
// The anchor fusion plans only the top-level block of main_graph, so the pass
// rewrites only the ops of that block.

#include "KernelOutline.h"
#include "RocMlirFusionPredicates.h"

#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_ROCMLIRPREFUSIONPASS
#include "hip/Dialect/Transforms/Passes.h.inc"

namespace {

//===----------------------------------------------------------------------===//
// Constant single-index gather -> slice
//===----------------------------------------------------------------------===//

// The single in-range index of a constant scalar or one-element `indices`,
// normalized against `axisSize`, if it is that.
std::optional<int64_t> singleConstantIndex(Value indices, int64_t axisSize) {
  Attribute attr;
  if (auto carrier = indices.getDefiningOp<ConstantOp>())
    attr = carrier.getValueAttr();
  else
    matchPattern(indices, m_Constant(&attr));
  auto ints = dyn_cast_or_null<DenseIntElementsAttr>(attr);
  if (!ints || ints.getNumElements() != 1)
    return std::nullopt;
  int64_t index = (*ints.getValues<APInt>().begin()).getSExtValue();
  if (index < 0)
    index += axisSize;
  if (index < 0 || index >= axisSize)
    return std::nullopt;
  return index;
}

// Whether the anchor pass makes `module` a kernel of its own. This follows
// outlinesAlone in FuseRocMlirAnchor.cpp with standalone-elementwise on, its
// default: the module saves a launch, so it needs two ops besides inits,
// reshapes and slices, each lowering inside a rocMLIR kernel and safe under
// unsigned types, and no result of several may only transpose a kernel
// argument.
bool outlinesAlone(RocMlirElementwiseOp module) {
  Block &body = module.getBody().front();
  int launches = 0;
  for (Operation &op : body.without_terminator()) {
    if (!isSignlessSafeUnderUnsigned(&op))
      return false;
    if (isa<tensor::EmptyOp>(op) || isTosaLowerableReshape(&op) ||
        getFusableViewKind(&op) == ViewKind::Slice)
      continue;
    if (!isTosaLowerableInKernel(&op) && !isTosaLowerableQdq(&op))
      return false;
    ++launches;
  }
  if (launches < 2)
    return false;
  auto movesArgument = [](Value result) {
    auto transpose = result.getDefiningOp<TransposeOp>();
    if (!transpose)
      return false;
    Value source = transpose.getInput();
    while (Operation *def = source.getDefiningOp()) {
      if (!isTosaLowerableReshape(def))
        return false;
      source = def->getOperand(0);
    }
    return true;
  };
  auto yield = cast<YieldOp>(body.getTerminator());
  return yield.getValues().size() == 1 ||
         llvm::none_of(yield.getValues(), movesArgument);
}

// Whether the anchor fusion will likely take `module` into a kernel: as the
// prologue or epilogue of an anchor it touches, or as a kernel of its own.
bool likelyInKernel(RocMlirElementwiseOp module) {
  for (Value input : module.getInputs())
    if (Operation *def = input.getDefiningOp(); def && isAnchorOp(def))
      return true;
  for (Value result : module.getResults())
    for (Operation *user : result.getUsers())
      if (isAnchorOp(user))
        return true;
  return outlinesAlone(module);
}

// A module takes each input once, however many of its ops read it. Inlined
// back, each of those ops would copy the slice, so the module's block
// argument for `use` must have one reader, through fusable views.
bool hasOneReaderInside(RocMlirElementwiseOp module, OpOperand &use) {
  Value arg = module.getBody().front().getArgument(use.getOperandNumber());
  while (arg.hasOneUse()) {
    Operation *reader = *arg.getUsers().begin();
    if (!getFusableViewKind(reader) || reader->getNumResults() != 1)
      return true;
    arg = reader->getResult(0);
  }
  return false;
}

// Whether `value` has one reader and that reader will likely run in a rocMLIR
// kernel: an anchor, a module the fusion takes, or a fusable view whose
// result in turn qualifies. A slice the fusion still declines then costs one
// copy for its one reader, about what the gather cost.
bool feedsFusionCandidate(Value value) {
  if (!value.hasOneUse())
    return false;
  OpOperand &use = *value.use_begin();
  Operation *reader = use.getOwner();
  if (isAnchorOp(reader))
    return true;
  if (auto module = dyn_cast<RocMlirElementwiseOp>(reader))
    return likelyInKernel(module) && hasOneReaderInside(module, use);
  return getFusableViewKind(reader) && reader->getNumResults() == 1 &&
         feedsFusionCandidate(reader->getResult(0));
}

// A gather of one constant index reads a size-1 slice of the gathered axis,
// which a kernel that reads it absorbs as a view:
//
//   %y = hip.gather(%ctx) ins(%x, %c1 : tensor<2x3x5x2xf32>, tensor<i64>)
//                         outs(%e : tensor<2x3x5xf32>) {axis = 3}
//
// becomes
//
//   %s = tensor.extract_slice %x[0, 0, 0, 1] [2, 3, 5, 1] [1, 1, 1, 1]
//   %y = tensor.collapse_shape %s [[0], [1], [2, 3]]  // tensor<2x3x5xf32>
//
// A one-element 1-D index keeps the unit dim, so only the slice is emitted.
// Integer data stays a gather: rocMLIR kernels take floating-point data. An
// identical gather is skipped too: CSE would merge the two slices into one
// value with two readers.
struct GatherAsSlice : OpRewritePattern<GatherOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(GatherOp gather,
                                PatternRewriter &rewriter) const override {
    Value data = gather.getData();
    auto dataType = dyn_cast<RankedTensorType>(data.getType());
    auto indicesType =
        dyn_cast<RankedTensorType>(gather.getIndices().getType());
    auto resultType =
        dyn_cast<RankedTensorType>(gather->getResult(0).getType());
    if (!dataType || !indicesType || !resultType ||
        !dataType.hasStaticShape() || !indicesType.hasStaticShape() ||
        !resultType.hasStaticShape() ||
        !isa<FloatType>(dataType.getElementType()) ||
        resultType.getElementType() != dataType.getElementType() ||
        indicesType.getNumElements() != 1 || indicesType.getRank() > 1)
      return rewriter.notifyMatchFailure(gather, "not a static float gather "
                                                 "of one index");
    int64_t rank = dataType.getRank();
    int64_t axis = gather.getAxis();
    if (axis < 0)
      axis += rank;
    if (axis < 0 || axis >= rank)
      return rewriter.notifyMatchFailure(gather, "axis out of range");
    int64_t axisSize = dataType.getDimSize(axis);
    std::optional<int64_t> index =
        singleConstantIndex(gather.getIndices(), axisSize);
    if (!index)
      return rewriter.notifyMatchFailure(gather, "no constant in-range index");
    if (!feedsFusionCandidate(gather->getResult(0)))
      return rewriter.notifyMatchFailure(gather, "no single fusable reader");
    for (Operation *user : data.getUsers()) {
      auto other = dyn_cast<GatherOp>(user);
      if (other && other != gather && other.getData() == data &&
          other.getAxis() == gather.getAxis() &&
          other.getIndices().getType() == indicesType &&
          singleConstantIndex(other.getIndices(), axisSize) == index)
        return rewriter.notifyMatchFailure(gather, "identical gather");
    }

    SmallVector<int64_t> sliceShape(dataType.getShape());
    sliceShape[axis] = 1;
    bool keepsUnitDim = indicesType.getRank() == 1;
    SmallVector<int64_t> expectedShape(sliceShape);
    if (!keepsUnitDim)
      expectedShape.erase(expectedShape.begin() + axis);
    if (ArrayRef<int64_t>(expectedShape) != resultType.getShape())
      return rewriter.notifyMatchFailure(gather, "unexpected result shape");

    Location loc = gather.getLoc();
    SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
    offsets[axis] = rewriter.getIndexAttr(*index);
    SmallVector<OpFoldResult> sizes;
    for (int64_t d : sliceShape)
      sizes.push_back(rewriter.getIndexAttr(d));
    SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
    auto sliceType =
        RankedTensorType::get(sliceShape, dataType.getElementType());
    Value result = tensor::ExtractSliceOp::create(
        rewriter, loc, sliceType, data, offsets, sizes, strides);
    if (!keepsUnitDim) {
      // Fold the unit dim into a neighbour; a rank-1 slice collapses to
      // rank 0.
      SmallVector<ReassociationIndices> groups;
      if (rank > 1) {
        for (int64_t d = 0; d < rank; ++d)
          if (d != axis)
            groups.push_back({d});
        if (axis == rank - 1)
          groups.back().push_back(axis);
        else
          groups[axis].insert(groups[axis].begin(), axis);
      }
      result = tensor::CollapseShapeOp::create(rewriter, loc, resultType,
                                               result, groups);
    }
    Value init = gather.getOutput();
    rewriter.replaceOp(gather, result);
    if (auto empty = init.getDefiningOp<tensor::EmptyOp>();
        empty && empty->use_empty())
      rewriter.eraseOp(empty);
    return success();
  }
};

// A concat, along a new unit axis, of equal slices that tile one tensor along
// another axis only moves elements: it splits the sliced axis and transposes.
//
//   %s_k = tensor.extract_slice %x[0, 12k, 0, 0] [1, 12, 256, 256] [1, 1, 1, 1]
//   %e_k = tensor.expand_shape %s_k [[0], [1], [2, 3], [4]]  // 1x12x1x256x256
//   %c   = hip.concat(%ctx) ins(%e_0, ..., %e_7) {axis = 2}   // 1x12x8x256x256
//
// becomes
//
//   %y = tensor.expand_shape %x [[0], [1, 2], [3], [4]]      // 1x8x12x256x256
//   %c = hip.transpose(%ctx) ins(%y) {perm = [0, 2, 1, 3, 4]}
//
// which a kernel that writes %x can take as views of its output instead of a
// concat kernel. A transpose that is the concat's only reader joins the same
// transpose.
struct ConcatOfSlicesAsTranspose : OpRewritePattern<ConcatOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ConcatOp concat,
                                PatternRewriter &rewriter) const override {
    auto resultType =
        dyn_cast<RankedTensorType>(concat->getResult(0).getType());
    if (!resultType || !resultType.hasStaticShape())
      return rewriter.notifyMatchFailure(concat, "not a static concat");
    const int64_t rank = resultType.getRank();
    int64_t newAxis = concat.getAxis();
    if (newAxis < 0)
      newAxis += rank;
    auto inputs = concat.getInputs();
    const int64_t count = static_cast<int64_t>(inputs.size());
    if (newAxis < 0 || newAxis >= rank || count < 2 ||
        resultType.getDimSize(newAxis) != count)
      return rewriter.notifyMatchFailure(concat, "not a concat of unit slabs");

    Value source;
    int64_t axis = -1, size = -1;
    for (auto [k, input] : llvm::enumerate(inputs)) {
      auto expand = input.getDefiningOp<tensor::ExpandShapeOp>();
      auto slice = expand
                       ? expand.getSrc().getDefiningOp<tensor::ExtractSliceOp>()
                       : tensor::ExtractSliceOp();
      if (!slice || !slice.hasUnitStride() ||
          !slice.getSourceType().hasStaticShape() ||
          slice.getSourceType().getRank() != rank - 1)
        return rewriter.notifyMatchFailure(concat, "input is not an expanded "
                                                   "unit-stride slice");
      // The expand only inserts the unit dim at the concat axis.
      SmallVector<int64_t> expected(slice.getType().getShape());
      expected.insert(expected.begin() + newAxis, 1);
      if (ArrayRef<int64_t>(expected) != expand.getResultType().getShape())
        return rewriter.notifyMatchFailure(concat, "expand moves more than a "
                                                   "unit dim");
      if (k == 0)
        source = slice.getSource();
      else if (slice.getSource() != source)
        return rewriter.notifyMatchFailure(concat, "slices of several tensors");
      ArrayRef<int64_t> offsets = slice.getStaticOffsets();
      ArrayRef<int64_t> sizes = slice.getStaticSizes();
      ArrayRef<int64_t> full = slice.getSourceType().getShape();
      int64_t sliced = -1;
      for (int64_t d = 0; d < rank - 1; ++d) {
        if (ShapedType::isDynamic(offsets[d]) ||
            ShapedType::isDynamic(sizes[d]))
          return rewriter.notifyMatchFailure(concat, "dynamic slice");
        if (sizes[d] == full[d] && offsets[d] == 0)
          continue;
        if (sliced >= 0)
          return rewriter.notifyMatchFailure(concat, "slice cuts two axes");
        sliced = d;
      }
      if (sliced < 0)
        return rewriter.notifyMatchFailure(concat, "slice takes everything");
      if (k == 0) {
        axis = sliced;
        size = sizes[sliced];
      }
      if (sliced != axis || sizes[sliced] != size ||
          offsets[sliced] != static_cast<int64_t>(k) * size)
        return rewriter.notifyMatchFailure(concat, "slices do not tile the "
                                                   "axis in order");
    }
    auto sourceType = cast<RankedTensorType>(source.getType());
    if (count * size != sourceType.getDimSize(axis))
      return rewriter.notifyMatchFailure(concat,
                                         "slices do not cover the axis");

    // %y splits `axis` into [count, size].
    SmallVector<int64_t> splitShape(sourceType.getShape());
    splitShape[axis] = size;
    splitShape.insert(splitShape.begin() + axis, count);
    SmallVector<ReassociationIndices> groups;
    for (int64_t d = 0; d < rank - 1; ++d) {
      if (d < axis)
        groups.push_back({d});
      else if (d == axis)
        groups.push_back({d, d + 1});
      else
        groups.push_back({d + 1});
    }
    // Concat position i reads split position perm[i]: the source axes in
    // order (the sliced one is now its `size` part), with `count` inserted at
    // the concat axis.
    SmallVector<int64_t> perm;
    for (int64_t d = 0; d < rank - 1; ++d)
      perm.push_back(d < axis ? d : d + 1);
    perm.insert(perm.begin() + newAxis, axis);

    Operation *replaced = concat;
    RankedTensorType finalType = resultType;
    if (concat->hasOneUse())
      if (auto next = dyn_cast<TransposeOp>(*concat->getUsers().begin())) {
        SmallVector<int64_t> composed;
        for (Attribute p : next.getPerm())
          composed.push_back(perm[cast<IntegerAttr>(p).getInt()]);
        perm = std::move(composed);
        replaced = next;
        finalType = cast<RankedTensorType>(next->getResult(0).getType());
      }

    Location loc = concat.getLoc();
    auto splitType =
        RankedTensorType::get(splitShape, sourceType.getElementType());
    Value split =
        tensor::ExpandShapeOp::create(rewriter, loc, splitType, source, groups);
    Value init = tensor::EmptyOp::create(rewriter, loc, finalType.getShape(),
                                         finalType.getElementType());
    Value transposed =
        TransposeOp::create(rewriter, loc, concat.getCtx(), split, init,
                            rewriter.getI64ArrayAttr(perm))
            .getResult(0);
    rewriter.replaceOp(replaced, transposed);
    if (replaced != concat.getOperation())
      rewriter.eraseOp(concat);
    return success();
  }
};

struct RocMlirPreFusionPass
    : public impl::RocMlirPreFusionPassBase<RocMlirPreFusionPass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.getSymName() != "main_graph" || funcOp.isExternal())
      return;
    RewritePatternSet patterns(&getContext());
    patterns.add<GatherAsSlice, ConcatOfSlicesAsTranspose>(&getContext());
    // Only the existing ops of the top-level block, without folding, so the
    // pass changes nothing that its patterns do not match.
    SmallVector<Operation *> ops = llvm::map_to_vector(
        funcOp.getBody().front(), [](Operation &op) { return &op; });
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingOps);
    config.enableFolding(false);
    (void)applyOpPatternsGreedily(ops, std::move(patterns), config);
  }
};

} // namespace
} // namespace mlir::hip
