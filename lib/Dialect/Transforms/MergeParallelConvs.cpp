/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Convolutions that read the same input with the same geometry differ only in
// their filters, so one convolution with the filters stacked computes all of
// them, and each original result is a channel slice of it:
//
//   %a = hip.conv(%ctx) ins(%x, %wa, %ba : ..., tensor<96x192x1x1xf16>, ...)
//   %ra = hip.max(%ctx) ins(%a, %zero : ...)
//   %b = hip.conv(%ctx) ins(%x, %wb, %bb : ..., tensor<16x192x1x1xf16>, ...)
//   %rb = hip.max(%ctx) ins(%b, %zero : ...)
//   %c = hip.conv(%ctx) ins(%ra, ...)        // 3x3
//   %d = hip.conv(%ctx) ins(%rb, ...)        // 5x5
//
// becomes
//
//   %w = hip.constant ... : tensor<112x192x1x1xf16>     // wa, then wb
//   %m = hip.conv(%ctx) ins(%x, %w, %b : ...)           // 112 channels
//   %r = hip.max(%ctx) ins(%m, %zero : ...)
//   %ra = tensor.extract_slice %r[0, 0, 0, 0] [1, 96, 28, 28] [1, 1, 1, 1]
//   %rb = tensor.extract_slice %r[0, 96, 0, 0] [1, 16, 28, 28] [1, 1, 1, 1]
//   %c = hip.conv(%ctx) ins(%ra, ...)
//   %d = hip.conv(%ctx) ins(%rb, ...)
//
// The rocMLIR fusion reads each slice inside the kernel of its reader, so one
// conv kernel replaces several. A slice that no kernel reads would be a copy,
// so only the convolutions whose result goes to one anchor are merged.

#include "KernelOutline.h"
#include "RocMlirFusionPredicates.h"

#include "hip/Dialect/IR/HipConstantData.h"
#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/Transforms/Passes.h"

#include <llvm/ADT/MapVector.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Interfaces/DestinationStyleOpInterface.h>

#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_MERGEPARALLELCONVSPASS
#include "hip/Dialect/Transforms/Passes.h.inc"

namespace {

// A convolution with the pointwise ops that follow it, each the only reader
// of the one before: the epilogue its kernel would take.
struct Branch {
  ConvOp conv;
  DenseElementsAttr weights;
  // Absent when the convolution has no bias.
  std::optional<DenseElementsAttr> bias;
  SmallVector<Operation *> epilogue;
  // The result of the last epilogue op, or of the convolution.
  Value end;
};

// The tensor operand of a pointwise op whose other inputs are inline scalar
// constants: the op then maps each element of that operand on its own.
OpOperand *getDataOperand(Operation *op) {
  auto dps = dyn_cast<DestinationStyleOpInterface>(op);
  if (!dps || dps.getNumDpsInits() != 1 || op->getNumResults() != 1)
    return nullptr;
  OpOperand *data = nullptr;
  for (OpOperand *input : dps.getDpsInputOperands()) {
    Value value = input->get();
    if (!isa<RankedTensorType>(value.getType()))
      continue;
    if (isInlineScalarConstant(value))
      continue;
    if (data)
      return nullptr;
    data = input;
  }
  return data;
}

// The pointwise ops that follow `value`, while each maps the elements of the
// one before on their own, keeps the type and is its only reader.
SmallVector<Operation *> getEpilogue(Value value) {
  SmallVector<Operation *> ops;
  while (value.hasOneUse()) {
    Operation *user = *value.getUsers().begin();
    if (!isFusablePointwise(user))
      break;
    OpOperand *data = getDataOperand(user);
    if (!data || data->get() != value ||
        user->getResult(0).getType() != value.getType())
      break;
    ops.push_back(user);
    value = user->getResult(0);
  }
  return ops;
}

// Whether two epilogue ops compute the same function of their data operand:
// the same op and attributes, and equal scalar constants in the same places.
bool isSameEpilogueOp(Operation *a, Operation *b) {
  if (a->getName() != b->getName() ||
      a->getAttrDictionary() != b->getAttrDictionary() ||
      a->getNumOperands() != b->getNumOperands())
    return false;
  OpOperand *dataA = getDataOperand(a);
  OpOperand *dataB = getDataOperand(b);
  if (dataA->getOperandNumber() != dataB->getOperandNumber())
    return false;
  auto dps = cast<DestinationStyleOpInterface>(a);
  for (OpOperand *input : dps.getDpsInputOperands()) {
    unsigned index = input->getOperandNumber();
    if (input == dataA || !isa<RankedTensorType>(input->get().getType()))
      continue;
    auto constA = input->get().getDefiningOp<ConstantOp>();
    auto constB = b->getOperand(index).getDefiningOp<ConstantOp>();
    if (!constA || !constB || constA.getValueAttr() != constB.getValueAttr() ||
        constA.getType() != constB.getType())
      return false;
  }
  return true;
}

bool isSameEpilogue(ArrayRef<Operation *> a, ArrayRef<Operation *> b) {
  return a.size() == b.size() && llvm::all_of(llvm::zip(a, b), [](auto pair) {
           return isSameEpilogueOp(std::get<0>(pair), std::get<1>(pair));
         });
}

// Whether `value` has one reader and that reader is an anchor, possibly
// through views that a kernel absorbs on its input. The slice that replaces
// `value` is then one more such view.
bool feedsOneAnchor(Value value) {
  while (value.hasOneUse()) {
    OpOperand &use = *value.use_begin();
    Operation *reader = use.getOwner();
    if (auto conv = dyn_cast<ConvOp>(reader))
      return conv.getInput() == value;
    if (isAnchorOp(reader))
      return true;
    if (!allowsInputView(reader) || reader->getNumResults() != 1)
      return false;
    value = reader->getResult(0);
  }
  return false;
}

// Whether two convolutions of the same input differ only in their filters.
bool hasSameGeometry(ConvOp a, ConvOp b) {
  auto wa = cast<RankedTensorType>(a.getWeights().getType());
  auto wb = cast<RankedTensorType>(b.getWeights().getType());
  auto ra = cast<RankedTensorType>(a->getResult(0).getType());
  auto rb = cast<RankedTensorType>(b->getResult(0).getType());
  return a.getCtx() == b.getCtx() && a.getKernelShape() == b.getKernelShape() &&
         a.getStrides() == b.getStrides() && a.getPads() == b.getPads() &&
         a.getDilations() == b.getDilations() &&
         wa.getElementType() == wb.getElementType() &&
         wa.getShape().drop_front() == wb.getShape().drop_front() &&
         ra.getElementType() == rb.getElementType() &&
         ra.getRank() == rb.getRank() && ra.getDimSize(0) == rb.getDimSize(0) &&
         ra.getShape().drop_front(2) == rb.getShape().drop_front(2);
}

// The elements of `attr` as bytes, a splat written out.
void appendBytes(DenseElementsAttr attr, SmallVectorImpl<char> &bytes) {
  ArrayRef<char> raw = attr.getRawData();
  if (!attr.isSplat()) {
    bytes.append(raw.begin(), raw.end());
    return;
  }
  for (int64_t i = 0, e = attr.getNumElements(); i < e; ++i)
    bytes.append(raw.begin(), raw.end());
}

// A candidate: a single-group float convolution on static shapes whose filter
// and bias can be read here.
std::optional<Branch> getBranch(ConvOp conv) {
  if (conv->getNumResults() != 1 || conv.getGroup() != 1)
    return std::nullopt;
  auto inputType = dyn_cast<RankedTensorType>(conv.getInput().getType());
  auto weightType = dyn_cast<RankedTensorType>(conv.getWeights().getType());
  auto resultType = dyn_cast<RankedTensorType>(conv->getResult(0).getType());
  if (!inputType || !weightType || !resultType || !inputType.hasStaticShape() ||
      !weightType.hasStaticShape() || !resultType.hasStaticShape() ||
      resultType.getRank() < 3)
    return std::nullopt;
  Type elementType = resultType.getElementType();
  // The filters are stacked as bytes, so they must be whole-byte floats of
  // the result's type.
  if (!(elementType.isF16() || elementType.isBF16() || elementType.isF32()) ||
      weightType.getElementType() != elementType ||
      weightType.getDimSize(0) != resultType.getDimSize(1))
    return std::nullopt;
  auto weightConst = conv.getWeights().getDefiningOp<ConstantOp>();
  if (!weightConst)
    return std::nullopt;
  Branch branch;
  branch.conv = conv;
  if (Value bias = conv.getBias()) {
    auto biasType = dyn_cast<RankedTensorType>(bias.getType());
    auto biasConst = bias.getDefiningOp<ConstantOp>();
    if (!biasType || !biasConst || biasType.getRank() != 1 ||
        biasType.getDimSize(0) != resultType.getDimSize(1) ||
        biasType.getElementType() != elementType)
      return std::nullopt;
    FailureOr<DenseElementsAttr> data = readConstantData(biasConst, biasType);
    if (failed(data))
      return std::nullopt;
    branch.bias = *data;
  }
  FailureOr<DenseElementsAttr> data = readConstantData(weightConst, weightType);
  if (failed(data))
    return std::nullopt;
  branch.weights = *data;
  branch.epilogue = getEpilogue(conv->getResult(0));
  branch.end = branch.epilogue.empty() ? conv->getResult(0)
                                       : branch.epilogue.back()->getResult(0);
  return branch;
}

// Replaces the convolutions of `group`, which read one input with one
// geometry and have the same epilogue, by one convolution, one epilogue and a
// channel slice for each.
void mergeGroup(IRRewriter &rewriter, ArrayRef<Branch> group) {
  ConvOp first = group.front().conv;
  Location loc = first.getLoc();
  auto firstResult = cast<RankedTensorType>(first->getResult(0).getType());
  auto firstWeights = cast<RankedTensorType>(first.getWeights().getType());
  Type elementType = firstResult.getElementType();

  int64_t channels = 0;
  bool anyBias = false;
  SmallVector<char> weightBytes, biasBytes;
  for (const Branch &branch : group) {
    int64_t own = cast<RankedTensorType>(branch.conv->getResult(0).getType())
                      .getDimSize(1);
    channels += own;
    anyBias |= branch.bias.has_value();
    appendBytes(branch.weights, weightBytes);
  }
  if (anyBias) {
    size_t width = elementType.getIntOrFloatBitWidth() / 8;
    for (const Branch &branch : group) {
      if (branch.bias) {
        appendBytes(*branch.bias, biasBytes);
        continue;
      }
      // A convolution without a bias adds zero.
      int64_t own = cast<RankedTensorType>(branch.conv->getResult(0).getType())
                        .getDimSize(1);
      biasBytes.append(own * width, 0);
    }
  }

  SmallVector<int64_t> weightShape(firstWeights.getShape());
  weightShape[0] = channels;
  SmallVector<int64_t> resultShape(firstResult.getShape());
  resultShape[1] = channels;
  auto weightType = RankedTensorType::get(weightShape, elementType);
  auto resultType = RankedTensorType::get(resultShape, elementType);

  // The first convolution of the group comes before every reader of the
  // group's results, so the merged ops go in front of it.
  rewriter.setInsertionPoint(first);
  Value weights = ConstantOp::create(rewriter, loc, weightType,
                                     DenseElementsAttr::getFromRawBuffer(
                                         weightType, weightBytes))
                      .getResult();
  SmallVector<Value> operands = {first.getCtx(), first.getInput(), weights};
  if (anyBias) {
    auto biasType = RankedTensorType::get({channels}, elementType);
    operands.push_back(ConstantOp::create(rewriter, loc, biasType,
                                          DenseElementsAttr::getFromRawBuffer(
                                              biasType, biasBytes))
                           .getResult());
  }
  operands.push_back(
      tensor::EmptyOp::create(rewriter, loc, resultShape, elementType));
  Value merged = ConvOp::create(rewriter, loc, TypeRange{resultType}, operands,
                                first->getAttrs())
                     .getResult(0);

  // One epilogue for all channels. Its scalar constants are cloned: those of
  // the first branch may come after the insertion point.
  for (Operation *op : group.front().epilogue) {
    OpOperand *data = getDataOperand(op);
    auto dps = cast<DestinationStyleOpInterface>(op);
    Operation *clone = rewriter.clone(*op);
    for (OpOperand *input : dps.getDpsInputOperands()) {
      unsigned index = input->getOperandNumber();
      if (input == data)
        clone->setOperand(index, merged);
      else if (auto constant = input->get().getDefiningOp<ConstantOp>()) {
        rewriter.setInsertionPoint(clone);
        clone->setOperand(
            index, rewriter.clone(*constant.getOperation())->getResult(0));
      }
    }
    rewriter.setInsertionPoint(clone);
    clone->setOperand(
        dps.getDpsInitsMutable()[0].getOperandNumber(),
        tensor::EmptyOp::create(rewriter, loc, resultShape, elementType));
    clone->getResult(0).setType(resultType);
    rewriter.setInsertionPointAfter(clone);
    merged = clone->getResult(0);
  }

  int64_t rank = resultType.getRank();
  int64_t offset = 0;
  for (const Branch &branch : group) {
    auto ownType = cast<RankedTensorType>(branch.conv->getResult(0).getType());
    SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
    offsets[1] = rewriter.getIndexAttr(offset);
    SmallVector<OpFoldResult> sizes;
    for (int64_t d : ownType.getShape())
      sizes.push_back(rewriter.getIndexAttr(d));
    SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
    Value slice = tensor::ExtractSliceOp::create(rewriter, loc, ownType, merged,
                                                 offsets, sizes, strides);
    offset += ownType.getDimSize(1);

    // The branch's ops, last first, each with the destination it wrote.
    SmallVector<Operation *> dead(llvm::reverse(branch.epilogue));
    dead.push_back(branch.conv);
    rewriter.replaceAllUsesWith(branch.end, slice);
    for (Operation *op : dead) {
      SmallVector<Value> inputs(op->getOperands());
      rewriter.eraseOp(op);
      for (Value input : inputs)
        if (Operation *def = input.getDefiningOp();
            def && isa<tensor::EmptyOp, ConstantOp>(def) && def->use_empty())
          rewriter.eraseOp(def);
    }
  }
}

struct MergeParallelConvsPass
    : public impl::MergeParallelConvsPassBase<MergeParallelConvsPass> {
  void runOnOperation() override {
    // The anchor fusion plans only the top-level block of main_graph; only
    // there does a kernel read the slices.
    func::FuncOp funcOp = getOperation();
    if (funcOp.getSymName() != "main_graph" || funcOp.isExternal())
      return;

    // The convolutions of each input, in program order.
    llvm::MapVector<Value, SmallVector<ConvOp>> readers;
    for (Operation &op : funcOp.getBody().front())
      if (auto conv = dyn_cast<ConvOp>(&op))
        readers[conv.getInput()].push_back(conv);

    IRRewriter rewriter(&getContext());
    for (auto &[input, convs] : readers) {
      if (convs.size() < 2)
        continue;
      // Only a result that one anchor reads becomes a slice inside a kernel.
      SmallVector<Branch> candidates;
      for (ConvOp conv : convs)
        if (std::optional<Branch> branch = getBranch(conv))
          if (feedsOneAnchor(branch->end))
            candidates.push_back(std::move(*branch));

      // Group the candidates that agree in geometry and epilogue.
      SmallVector<SmallVector<Branch>> groups;
      for (Branch &branch : candidates) {
        auto *group = llvm::find_if(groups, [&](SmallVector<Branch> &g) {
          return hasSameGeometry(g.front().conv, branch.conv) &&
                 isSameEpilogue(g.front().epilogue, branch.epilogue);
        });
        if (group == groups.end())
          groups.emplace_back().push_back(std::move(branch));
        else
          group->push_back(std::move(branch));
      }
      for (SmallVector<Branch> &group : groups)
        if (group.size() >= 2)
          mergeGroup(rewriter, group);
    }
  }
};

} // namespace
} // namespace mlir::hip
