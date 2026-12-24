/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WeightPrefetch.cpp - Weights read while the memory idles ----------===//
//
// A decode step alternates projections, which stream their weights at the
// memory's bandwidth, with latency-bound work (norms, RoPE, cache writes,
// attention over a short cache, routing) that leaves the memory idle. After
// each projection this pass reads the next projection's leading weights on
// a side stream (hip.prefetch), as many as the work in between should take
// to run, so that the next projection finds them in the last-level cache.
// An attention in between contributes the bytes it streams, read at run time
// from its mask's extent: over a long cache the prefetch is dropped (the
// attention would evict it), as it is for a prompt's step (the projection's
// activation rows, at run time).
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

namespace mlir {
namespace hip {

namespace {

// The weight bytes a prefetch reads in the time a latency-bound kernel and
// the gap before the next take.
constexpr int64_t kBytesPerKernel = int64_t{1280} << 10;
// A window of one kernel (a norm) is over before a prefetch gets far: what it
// reads then competes with the projection's own reads.
constexpr int64_t kMinKernels = 2;

/// A packed weight read from `offset` for `bytes`.
struct WeightRead {
  Value source;
  int64_t offset = 0;
  int64_t bytes = 0;
};

/// `value` through reshapes and casts, which keep its bytes where they are:
/// a function argument, for a weight.
Value throughReshapes(Value value) {
  while (Operation *definer = value.getDefiningOp()) {
    if (!isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp, tensor::CastOp,
             tensor::ReshapeOp>(definer))
      break;
    value = definer->getOperand(0);
  }
  return value;
}

int64_t tensorBytes(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || type.getEncoding() || !type.hasStaticShape() ||
      !type.getElementType().isIntOrFloat() ||
      type.getElementTypeBitWidth() % 8)
    return 0;
  return type.getNumElements() * type.getElementTypeBitWidth() / 8;
}

std::optional<WeightRead> packedRows(Value weights, StringRef format, int64_t k,
                                     int64_t rows, int64_t rowOffset) {
  std::optional<kquant::Format> parsed = kquant::parseFormat(format);
  if (!parsed)
    return std::nullopt;
  std::optional<int64_t> offset =
      rowOffset == 0 ? std::optional<int64_t>(0)
                     : kquant::getPackedBytes(*parsed, rowOffset, k);
  std::optional<int64_t> bytes = kquant::getPackedBytes(*parsed, rows, k);
  if (!offset || !bytes || *offset + *bytes > tensorBytes(weights))
    return std::nullopt;
  return WeightRead{weights, *offset, *bytes};
}

/// The weights `op` streams, which a prefetch can read ahead: a dense
/// projection's (a GLU's two, read side by side). Empty for any other op.
SmallVector<WeightRead> weightReads(Operation *op) {
  SmallVector<WeightRead> reads;
  auto add = [&](std::optional<WeightRead> read) {
    if (read)
      reads.push_back(*read);
  };
  if (auto matmul = dyn_cast<KQuantMatmulQ8_1Op>(op))
    add(packedRows(matmul.getPackedWeights(), matmul.getFormat(), matmul.getK(),
                   matmul.getN(), matmul.getRowOffset()));
  else if (auto matmul = dyn_cast<KQuantMatmulOp>(op))
    add(packedRows(matmul.getPackedWeights(), matmul.getFormat(), matmul.getK(),
                   matmul.getN(), 0));
#ifdef HIP_KQUANT_MAX_PARTS
  else if (auto parts = dyn_cast<KQuantMatmulQ8_1PartsOp>(op))
    // The launch's first rows are the first part's.
    add(packedRows(parts.getPackedWeights().front(), parts.getFormat(),
                   parts.getK(), parts.getNs().front(),
                   parts.getRowOffsets().front()));
#endif
  else if (auto glu = dyn_cast<KQuantSwigluQ8_1Op>(op)) {
    add(packedRows(glu.getGateWeights(), glu.getGateFormat(), glu.getK(),
                   glu.getN(), glu.getGateRowOffset()));
    add(packedRows(glu.getUpWeights(), glu.getUpFormat(), glu.getK(),
                   glu.getN(), glu.getUpRowOffset()));
    if (reads.size() != 2)
      reads.clear();
  }
#ifdef HIP_HAS_GGML_DENSE_MATMUL
  else if (auto dense = dyn_cast<MatmulOp>(op)) {
    if (int64_t bytes = tensorBytes(dense.getB()))
      reads.push_back({dense.getB(), 0, bytes});
  }
#endif
  return reads;
}

/// Whether `op` streams memory at its bandwidth: a projection, routed or
/// not. (An attention's stream depends on its cache: counted apart.)
bool streams(Operation *op) {
#ifdef HIP_HAS_GGML_DENSE_MATMUL
  if (auto dense = dyn_cast<MatmulOp>(op))
    return dense.getConstantB() && !dense.getTransA() && dense.getTransB();
#endif
  return isa<KQuantMatmulQ8_1Op, KQuantMatmulOp,
#ifdef HIP_KQUANT_MAX_PARTS
             KQuantMatmulQ8_1PartsOp,
#endif
             KQuantSwigluQ8_1Op, KQuantMulMatIdQ8_1Op,
             KQuantMulMatIdSwigluQ8_1Op, KQuantMulMatIdWeightedSumQ8_1Op>(op);
}

/// The activation `op` multiplies: its rows' extent is the prefetch's guard.
Value activationOf(Operation *op) {
  if (auto matmul = dyn_cast<KQuantMatmulQ8_1Op>(op))
    return matmul.getQuantizedActivation();
  if (auto matmul = dyn_cast<KQuantMatmulOp>(op))
    return matmul.getActivation();
#ifdef HIP_KQUANT_MAX_PARTS
  if (auto parts = dyn_cast<KQuantMatmulQ8_1PartsOp>(op))
    return parts.getQuantizedActivation();
#endif
  if (auto glu = dyn_cast<KQuantSwigluQ8_1Op>(op))
    return glu.getQuantizedActivation();
#ifdef HIP_HAS_GGML_DENSE_MATMUL
  if (auto dense = dyn_cast<MatmulOp>(op))
    return dense.getA();
#endif
  return {};
}

Value extentAtStart(OpBuilder &builder, Value size, Operation *start) {
  auto available = [&](Value value) {
    Operation *def = value.getDefiningOp();
    return !def || def->getBlock() != start->getBlock() || def == start ||
           def->isBeforeInBlock(start);
  };
  while (!available(size)) {
    auto dim = size.getDefiningOp<tensor::DimOp>();
    if (!dim || !dim.getConstantIndex())
      return {};
    int64_t axis = *dim.getConstantIndex();
    Value source = dim.getSource();
    while (!available(source)) {
      auto result = cast<OpResult>(source);
      auto dps = dyn_cast<DestinationStyleOpInterface>(result.getOwner());
      if (!dps || result.getResultNumber() >= dps.getNumDpsInits())
        break;
      source = dps.getDpsInitOperand(result.getResultNumber())->get();
    }
    auto type = dyn_cast<RankedTensorType>(source.getType());
    if (!type || axis < 0 || axis >= type.getRank())
      return {};
    if (!type.isDynamicDim(axis))
      return arith::ConstantIndexOp::create(builder, dim.getLoc(),
                                            type.getDimSize(axis));
    if (available(source))
      return tensor::DimOp::create(builder, dim.getLoc(), source, axis);
    if (auto expand = source.getDefiningOp<tensor::ExpandShapeOp>()) {
      size = expand.getOutputShape()[type.getDynamicDimIndex(axis)];
      continue;
    }
    auto empty = source.getDefiningOp<tensor::EmptyOp>();
    if (!empty)
      return {};
    size = empty.getDynamicSize(axis);
  }
  return size;
}

/// The rows of `projection`'s activation as an i64 at `start`: its values
/// over its row width, the values of the view it reshapes, whose dynamic
/// sizes must be there before `start`. Null when not.
Value activationRows(OpBuilder &builder, Operation *projection,
                     Operation *start, Location loc) {
  Value activation = activationOf(projection);
  auto type = activation ? dyn_cast<RankedTensorType>(activation.getType())
                         : RankedTensorType{};
  if (!type || type.getRank() < 1 || type.isDynamicDim(type.getRank() - 1))
    return {};
  const int64_t width = type.getShape().back();
  if (width <= 0)
    return {};
  if (type.hasStaticShape())
    return arith::ConstantIntOp::create(builder, loc, builder.getI64Type(),
                                        type.getNumElements() / width);
  Value root = throughReshapes(activation);
  while (auto result = dyn_cast<OpResult>(root)) {
    auto dps = dyn_cast<DestinationStyleOpInterface>(result.getOwner());
    if (!dps || result.getResultNumber() >= dps.getNumDpsInits())
      break;
    root =
        throughReshapes(dps.getDpsInitOperand(result.getResultNumber())->get());
  }
  auto view = root.getDefiningOp<tensor::EmptyOp>();
  auto rootType = dyn_cast<RankedTensorType>(root.getType());
  if (!view || !rootType)
    return {};
  int64_t staticValues = 1;
  for (int64_t extent : rootType.getShape())
    if (!ShapedType::isDynamic(extent))
      staticValues *= extent;
  Value values;
  for (Value size : view.getDynamicSizes()) {
    size = extentAtStart(builder, size, start);
    if (!size)
      return {};
    Value cast =
        arith::IndexCastOp::create(builder, loc, builder.getI64Type(), size);
    values = values
                 ? arith::MulIOp::create(builder, loc, values, cast).getResult()
                 : cast;
  }
  if (!values || staticValues <= 0 ||
      (staticValues % width != 0 && width % staticValues != 0))
    return {};
  Value rows = arith::MulIOp::create(
      builder, loc, values,
      arith::ConstantIntOp::create(builder, loc, builder.getI64Type(),
                                   staticValues));
  return arith::DivSIOp::create(
      builder, loc, rows,
      arith::ConstantIntOp::create(builder, loc, builder.getI64Type(), width));
}

/// The bytes an attention streams, at `point`: its mask's key extent (a
/// function argument's) times a key and a value row's bytes; null when the
/// extent is not known there.
Value attentionBytes(OpBuilder &builder, TokenMajorGqaOp attention,
                     Location loc) {
  auto keyType = dyn_cast<RankedTensorType>(attention.getKeyCache().getType());
  auto valueType =
      dyn_cast<RankedTensorType>(attention.getValueCache().getType());
  auto maskType = dyn_cast<RankedTensorType>(attention.getMask().getType());
  if (!keyType || !valueType || !maskType || keyType.getRank() != 4 ||
      valueType.getRank() != 4 || maskType.getRank() < 1)
    return {};
  // The key extent from the mask's argument, there before the window.
  Value mask = throughReshapes(attention.getMask());
  auto argumentType = dyn_cast<RankedTensorType>(mask.getType());
  if (!isa<BlockArgument>(mask) || !argumentType ||
      argumentType.getRank() < 1 ||
      argumentType.getShape().back() != maskType.getShape().back())
    return {};
  auto rowBytes = [](RankedTensorType type) -> int64_t {
    if (type.isDynamicDim(2) || type.isDynamicDim(3) ||
        !type.getElementType().isIntOrFloat())
      return 0;
    return type.getDimSize(2) * type.getDimSize(3) *
           type.getElementTypeBitWidth() / 8;
  };
  const int64_t perKey = rowBytes(keyType) + rowBytes(valueType);
  if (perKey == 0)
    return {};
  Value keys =
      tensor::DimOp::create(builder, loc, mask, argumentType.getRank() - 1);
  Value count =
      arith::IndexCastOp::create(builder, loc, builder.getI64Type(), keys);
  return arith::MulIOp::create(
      builder, loc, count,
      arith::ConstantIntOp::create(builder, loc, builder.getI64Type(), perKey));
}

struct WeightPrefetch {
  void run(func::FuncOp function) {
    if (function.isExternal() || function.getNumArguments() == 0 ||
        !isa<ContextType>(function.getArgument(0).getType()))
      return;
    Value context = function.getArgument(0);
    Block &body = function.getBody().front();
    // The window since the last streaming op: its latency-bound kernels and
    // attentions, and where it starts.
    Operation *windowStart = nullptr;
    int64_t kernels = 0;
    SmallVector<TokenMajorGqaOp> attentions;
    SmallVector<Operation *> ops;
    for (Operation &op : body)
      ops.push_back(&op);
    for (Operation *op : ops) {
      if (streams(op)) {
        SmallVector<WeightRead> reads = weightReads(op);
        const int64_t budget = kernels * kBytesPerKernel;
        if (windowStart && kernels >= kMinKernels && !reads.empty())
          prefetch(context, windowStart, op, reads, budget, attentions);
        windowStart = op;
        kernels = 0;
        attentions.clear();
        continue;
      }
      if (auto attention = dyn_cast<TokenMajorGqaOp>(op))
        attentions.push_back(attention);
      if (isa<DestinationStyleOpInterface>(op) &&
          isa<HipDialect>(op->getDialect()))
        ++kernels;
    }
  }

  /// After `start`, the leading bytes of each read, `budget` shared among
  /// them, with the window's attentions' streams as the competing bytes.
  void prefetch(Value context, Operation *start, Operation *projection,
                ArrayRef<WeightRead> reads, int64_t budget,
                ArrayRef<TokenMajorGqaOp> attentions) {
    OpBuilder builder(start->getContext());
    builder.setInsertionPointAfter(start);
    Location loc = start->getLoc();
    // Only a decode step's: a prompt's work keeps the device busy.
    Value rows = activationRows(builder, projection, start, loc);
    if (!rows)
      return;
    Value competing;
    for (TokenMajorGqaOp attention : attentions) {
      Value bytes = attentionBytes(builder, attention, loc);
      if (!bytes)
        return;
      competing = competing
                      ? arith::AddIOp::create(builder, loc, competing, bytes)
                            .getResult()
                      : bytes;
    }
    const int64_t share = budget / static_cast<int64_t>(reads.size());
    for (const WeightRead &read : reads) {
      // The weights' own buffer (a function argument): there before the
      // window starts, unlike the views the projection reads it through.
      Value source = throughReshapes(read.source);
      if (!isa<BlockArgument>(source) ||
          tensorBytes(source) != tensorBytes(read.source))
        continue;
      auto type = cast<RankedTensorType>(source.getType());
      auto bufferType = MemRefType::get(type.getShape(), type.getElementType());
      Value buffer = bufferization::ToBufferOp::create(builder, loc, bufferType,
                                                       source, true);
      PrefetchOp::create(builder, loc, context, buffer, competing, rows,
                         builder.getI64IntegerAttr(std::min(share, read.bytes)),
                         builder.getI64IntegerAttr(read.offset));
    }
  }
};

} // namespace

void scheduleGgmlWeightPrefetch(ModuleOp module) {
  for (auto function : module.getOps<func::FuncOp>())
    WeightPrefetch().run(function);
}

} // namespace hip
} // namespace mlir
