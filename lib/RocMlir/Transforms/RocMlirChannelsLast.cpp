/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Stores the activations passed between outlined rocMLIR convolution kernels
// channels-last. hip.conv and the ONNX graph are NCHW, so a convolution kernel
// gathers its implicit-GEMM K operand (channel, filter row, filter column) from
// a tensor whose contiguous dimension is the image width: rocMLIR loads it two
// bytes at a time. When the tensor is stored NHWC instead, the channels are
// contiguous and the loads are vectors.
//
// Each rewritten tensor stays NCHW in the IR of both kernels: the producer
// returns a transpose of its result, and the consumer transposes its argument
// back before using it. rocMLIR lowers both transposes to views, the first into
// the producer's store and the second into the consumer's loads, so no copy
// runs.
//
// Before:
//   %y = hip.rocmlir(%ctx) @mlir_conv_0 ins(%x, %w0, %b0) outs(%e0)
//       : tensor<1x64x576x672xf16>
//   %z = hip.rocmlir(%ctx) @mlir_conv_1 ins(%y, %w1, %b1) outs(%e1)
// After:
//   %y = hip.rocmlir(%ctx) @mlir_conv_0 ins(%x, %w0, %b0) outs(%e0n)
//       : tensor<1x576x672x64xf16>
//   %z = hip.rocmlir(%ctx) @mlir_conv_1 ins(%y, %w1, %b1) outs(%e1)
// with @mlir_conv_0 ending in hip.transpose {perm = [0, 2, 3, 1]} and
// @mlir_conv_1 starting with hip.transpose {perm = [0, 3, 1, 2]} of %arg0.
//
// A convolution that reads a channels-last tensor also takes its constant
// filter channels-last (OHWI), so that the filter loads are vectors too. That
// holds for a tensor this pass rewrote and for a tensor that the model stores
// channels-last, whose Transpose the anchor fusion took into the kernel.

#include "hip/RocMlir/Transforms/RocMlirChannelsLast.h"
#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/RocMlir/Transforms/Passes.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/SymbolTable.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/Support/raw_ostream.h>

namespace mlir::hip {
#define GEN_PASS_DEF_ROCMLIRCHANNELSLASTPASS
#include "hip/RocMlir/Transforms/Passes.h.inc"

namespace {

constexpr int64_t kToNhwc[] = {0, 2, 3, 1};
constexpr int64_t kToNchw[] = {0, 3, 1, 2};

// The single 2-D, ungrouped convolution of an outlined kernel, if it has one:
// a hip.conv or a hip.quant_conv.
struct SoleConv {
  Operation *op = nullptr;
  Value input, weights;
  explicit operator bool() const { return op != nullptr; }
};

SoleConv getSoleConv(func::FuncOp kernel) {
  SoleConv found;
  int64_t group = 1;
  bool several = false;
  kernel.walk([&](Operation *op) {
    SoleConv conv;
    int64_t g = 1;
    if (auto c = dyn_cast<ConvOp>(op)) {
      conv = {op, c.getInput(), c.getWeights()};
      g = c.getGroup();
    } else if (auto q = dyn_cast<QuantConvOp>(op)) {
      conv = {op, q.getInput(), q.getWeights()};
      g = q.getGroup();
    } else {
      return;
    }
    several |= found.op != nullptr;
    found = conv;
    group = g;
  });
  if (several || !found || group != 1)
    return {};
  auto type = dyn_cast<RankedTensorType>(found.op->getResult(0).getType());
  if (!type || type.getRank() != 4)
    return {};
  return found;
}

func::FuncOp getKernel(RocMlirOp dispatch) {
  return SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      dispatch, dispatch.getKernelAttr());
}

// The kernel of a dispatch and the number of uses of each kernel symbol,
// computed once per module. Asking SymbolTable for one kernel's uses walks the
// whole module, so asking per dispatch and per reader is quadratic in the
// kernel count: about a second on a 351-conv RRDB model whose trunk is
// above min-spatial.
class KernelIndex {
public:
  explicit KernelIndex(ModuleOp module) : symbols(module) {
    // The uses SymbolTable::getSymbolUses(kernel, module) returns: every
    // reference in the module body whose root is the kernel's name.
    if (std::optional<SymbolTable::UseRange> uses =
            SymbolTable::getSymbolUses(&module.getBodyRegion())) {
      usesKnown = true;
      for (const SymbolTable::SymbolUse &use : *uses)
        ++useCount[use.getSymbolRef().getRootReference()];
    }
  }

  func::FuncOp kernelOf(RocMlirOp dispatch) const {
    return symbols.lookup<func::FuncOp>(dispatch.getKernelAttr().getAttr());
  }

  bool hasSingleUse(func::FuncOp kernel) const {
    return usesKnown && useCount.lookup(kernel.getSymNameAttr()) == 1;
  }

private:
  SymbolTable symbols;
  llvm::DenseMap<StringAttr, unsigned> useCount;
  bool usesKnown = false;
};

// A kernel whose body has exactly one convolution and which only this dispatch
// calls, so its signature can change.
bool isConvKernelOf(RocMlirOp dispatch, const KernelIndex &index) {
  func::FuncOp kernel = index.kernelOf(dispatch);
  return kernel && bool(getSoleConv(kernel)) && index.hasSingleUse(kernel);
}

RankedTensorType permuted(RankedTensorType type, ArrayRef<int64_t> perm) {
  SmallVector<int64_t> shape;
  for (int64_t axis : perm)
    shape.push_back(type.getDimSize(axis));
  return type.clone(shape);
}

Value kernelContext(func::FuncOp kernel, OpBuilder &builder) {
  for (Operation &op : kernel.getBody().front())
    if (auto poison = dyn_cast<ub::PoisonOp>(op);
        poison && isa<ContextType>(poison.getType()))
      return poison;
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(&kernel.getBody().front());
  return ub::PoisonOp::create(builder, kernel.getLoc(),
                              ContextType::get(builder.getContext()));
}

Value createTranspose(OpBuilder &builder, Location loc, Value context,
                      Value input, ArrayRef<int64_t> perm) {
  auto type = cast<RankedTensorType>(input.getType());
  Value init = tensor::EmptyOp::create(
      builder, loc, permuted(type, perm).getShape(), type.getElementType());
  return TransposeOp::create(builder, loc, context, input, init,
                             builder.getI64ArrayAttr(perm))
      .getResult(0);
}

// Whether tensors of `type` are channels-last candidates on the target: a
// float or signless 8-bit integer type the target runs on matrix cores, in
// whole bytes.
bool isAccelType(Type type, const RocMlirChannelsLastOptions &options) {
  if ((!isa<FloatType>(type) && !type.isSignlessInteger(8)) ||
      type.getIntOrFloatBitWidth() % 8 != 0)
    return false;
  std::string name;
  llvm::raw_string_ostream os(name);
  type.print(os);
  return llvm::is_contained(options.accelTypes, name);
}

// A rank-4 static tensor of an element type the target has a matrix
// instruction for, big enough for the rule, with channels that fill whole
// vector loads.
bool isChannelsLastType(Type valueType, int64_t minSpatial,
                        const RocMlirChannelsLastOptions &options) {
  auto type = dyn_cast<RankedTensorType>(valueType);
  if (!type || type.getRank() != 4 || !type.hasStaticShape() ||
      !isAccelType(type.getElementType(), options) || options.vectorBytes <= 0)
    return false;
  const int64_t elementBytes = type.getElementTypeBitWidth() / 8;
  return (type.getDimSize(1) * elementBytes) % options.vectorBytes == 0 &&
         type.getDimSize(2) * type.getDimSize(3) >= minSpatial;
}

// The pads constant of a pad that can carry a channels-last tensor: a pad
// with compile-time pads for all four axes (no `axes`, no runtime fill
// value), which pads the same elements whatever order the tensor is stored
// in, so only its pads are permuted. Null otherwise.
ConstantOp carrierPads(PadOp pad) {
  if (pad.getAxes() || pad.getConstantValue() || pad->getNumResults() != 1)
    return nullptr;
  auto pads = pad.getPads().getDefiningOp<ConstantOp>();
  auto padsType = dyn_cast<RankedTensorType>(pad.getPads().getType());
  if (!pads || !padsType || !padsType.hasStaticShape() ||
      padsType.getRank() != 1 || padsType.getDimSize(0) != 8 ||
      !padsType.getElementType().isInteger(64))
    return nullptr;
  if (auto lower = pad.getStaticLowerPads(); lower && lower->size() != 4)
    return nullptr;
  if (failed(readConstantData(pads, padsType)))
    return nullptr;
  return pads;
}

// Whether `resize` can carry a channels-last tensor: a static rank-4 resize
// that keeps N and C and changes both H and W, with compile-time scales. The
// runtime kernel reads the layout from the extents that change
// (planHipResizeLaunch): on [N, H, W, C] it copies the prefix N and resamples
// the window (H, W, C), whose unchanged C axis it copies with vector loads,
// so the carrier is a retype. An unchanged H or W would move the boundary
// between prefix and window, so such a resize is not a carrier.
bool isCarrierResize(ResizeOp resize) {
  if (!resize.getRuntimeScales().empty() || resize->getNumResults() != 1)
    return false;
  // A saved launch (prefix_count / spatial_rank) names the channels-first
  // axes, and the lowering uses it as it is: such a resize is not retyped.
  if (resize->hasAttr("prefix_count") || resize->hasAttr("spatial_rank"))
    return false;
  auto in = dyn_cast<RankedTensorType>(resize.getInput().getType());
  auto out = dyn_cast<RankedTensorType>(resize->getResult(0).getType());
  if (!in || !out || in.getRank() != 4 || out.getRank() != 4 ||
      !in.hasStaticShape() || !out.hasStaticShape())
    return false;
  if (in.getDimSize(0) != out.getDimSize(0) ||
      in.getDimSize(1) != out.getDimSize(1) ||
      in.getDimSize(2) == out.getDimSize(2) ||
      in.getDimSize(3) == out.getDimSize(3))
    return false;
  if (ArrayAttr scales = resize.getScalesAttr()) {
    if (scales.size() != 4)
      return false;
    for (int64_t axis : {0, 1})
      if (cast<FloatAttr>(scales[axis]).getValueAsDouble() != 1.0)
        return false;
  }
  return true;
}

// Whether `pool` can carry a channels-last tensor: a channels-first pool in
// the class that has a channels-last kernel (a static K x K stride-K AVERAGE
// or MAX pool without padding, PoolOp::getChannelsLastClassKernel). The
// kernel reduces the same K * K elements per channel in the same order, so
// the carrier changes no value.
bool isCarrierPool(PoolOp pool) {
  return pool->getNumResults() == 1 && pool.getChannelsLast() == 0 &&
         pool.getChannelsLastClassKernel() != 0;
}

// The tensor a carrier reads and keeps the layout of, null when `op` is not
// a carrier op. It is operand 1 of the op (after the context).
Value carrierInput(Operation *op) {
  if (auto pad = dyn_cast<PadOp>(op))
    return pad.getData();
  if (auto resize = dyn_cast<ResizeOp>(op))
    return resize.getInput();
  if (auto pool = dyn_cast<PoolOp>(op))
    return pool.getInput();
  return nullptr;
}

// Whether a layout form leaves `conv` on the instance its channels-first
// form runs (winogradFormKeepsInstance), by the configuration already on the
// op (waves != 0), else the rule's. A residual conv runs a residual instance
// in either layout. The shapes are static.
bool formKeepsInstance(WinogradConvOp conv,
                       const RocMlirChannelsLastOptions &options) {
  if (conv.getResidual())
    return true;
  SmallVector<int64_t, 4> x = conv.getConvInputShape();
  const int64_t k = cast<ShapedType>(conv.getWeights().getType()).getDimSize(0);
  if (conv.getWaves() != 0)
    return hasResidualClassInstance(conv.getWaves(), conv.getFoldAtEnd(),
                                    conv.getFullTransform(), x[1]);
  return winogradFormKeepsInstance(*options.instanceParams, x[0], x[1], k);
}

// Whether `op` may produce a channels-last tensor as its result `index`: a
// convolution kernel that computes that result, a Winograd conv in the class
// of the channels-last store instances (a bias, K a multiple of 8, no view
// read; with a residual the residual must be in the set too, which
// qualifyingResults checks), or a carrier (a pad, a resize) -- an op that
// keeps the layout of its input, so it produces channels-last only when it
// reads channels-last (qualifyingResults checks that).
bool isProducer(Operation *op, unsigned index, const KernelIndex &kernels,
                const RocMlirChannelsLastOptions &options) {
  if (auto dispatch = dyn_cast<RocMlirOp>(op)) {
    if (!isConvKernelOf(dispatch, kernels))
      return false;
    func::FuncOp kernel = kernels.kernelOf(dispatch);
    auto ret = cast<func::ReturnOp>(kernel.getBody().front().getTerminator());
    // The kernel must compute the value it returns, not forward an argument.
    return !isa<BlockArgument>(ret.getOperand(index));
  }
  if (auto conv = dyn_cast<WinogradConvOp>(op)) {
    if (!options.winogradStore || conv.isF32() || conv->getNumResults() != 1 ||
        conv.getOutputNhwc() || conv.getInputView() != "none")
      return false;
    auto type = dyn_cast<RankedTensorType>(conv->getResult(0).getType());
    auto in = dyn_cast<RankedTensorType>(conv.getInput().getType());
    return type && type.getRank() == 4 && type.hasStaticShape() && in &&
           in.getRank() == 4 && in.hasStaticShape() &&
           WinogradConvOp::isLayoutClass(static_cast<bool>(conv.getBias()),
                                         type.getDimSize(1)) &&
           formKeepsInstance(conv, options);
  }
  if (auto pad = dyn_cast<PadOp>(op))
    return options.padCarrier && carrierPads(pad);
  if (auto resize = dyn_cast<ResizeOp>(op))
    return options.resizeCarrier && isCarrierResize(resize);
  if (auto pool = dyn_cast<PoolOp>(op))
    return options.poolCarrier && isCarrierPool(pool);
  return false;
}

// Whether the Winograd conv `conv` can read `use`, a tensor of the candidate
// set, channels-last: `use` is its input, the conv is in the class of
// the channels-last load instances (a bias, K a multiple of 8), and C is a
// multiple of 8 (the load is 8 channels wide)
// and the load rule admits the shape (options.winogradLoad, the clause list
// of the arch's parameter set). The rule is the Winograd layout choice: the
// vector load wins for few channels and on small images and loses for many
// channels on large ones (the lists are fitted from timings; no list is
// off). Unless the rule says behindWinograd, the tensor must also not come
// from a Winograd conv, directly or through carriers. A conv that reads a
// view's source in place has its own rule (winogradViewLoad). Returns why the
// conv refuses the tensor, null when it takes it.
const char *winogradLoadRefusal(WinogradConvOp conv, OpOperand &use,
                                const RocMlirChannelsLastOptions &options) {
  if (&use != &conv.getInputMutable())
    return "not its input operand";
  if (conv.isF32())
    return "fp32 Winograd conv";
  if (conv.getInputNhwc())
    return "already channels-last";
  if (conv.getInputView() != "none") {
    // A view read: only the DepthToSpace source has a channels-last form
    // (winogradViewLoad). The candidate is the source [N, 4 C, H, W]; the op
    // is in the shape class already.
    auto source = dyn_cast<RankedTensorType>(use.get().getType());
    if (!options.winogradViewLoad || conv.getInputView() != "d2s")
      return "view read without a channels-last form";
    if (!source || source.getRank() != 4 || !source.hasStaticShape() ||
        source.getDimSize(1) % 32 != 0)
      return "view source channels not a multiple of 32";
    return nullptr;
  }
  if (!options.winogradLoad.list)
    return "channels-last load off";
  if (!options.winogradLoad.behindWinograd) {
    Value root = use.get();
    while (Operation *def = root.getDefiningOp()) {
      Value carried = carrierInput(def);
      if (!carried)
        break;
      root = carried;
    }
    if (root.getDefiningOp<WinogradConvOp>())
      return "Winograd producer";
  }
  if (!conv.getBias() || conv->getNumResults() != 1)
    return "no channels-last load instance (no bias)";
  auto in = dyn_cast<RankedTensorType>(use.get().getType());
  auto weights = dyn_cast<RankedTensorType>(conv.getWeights().getType());
  if (!in || !weights || in.getRank() != 4 || !in.hasStaticShape() ||
      !weights.hasStaticShape())
    return "shape";
  // The candidate is [N, C, H, W] while the set is being chosen.
  const int64_t channels = in.getDimSize(1);
  if (channels % 8 != 0)
    return "channels not a multiple of 8";
  if (!options.winogradLoad.admits({channels, weights.getDimSize(0),
                                    in.getDimSize(2), in.getDimSize(3)}))
    return "channels above the load limit";
  if (!WinogradConvOp::isLayoutClass(true, weights.getDimSize(0)))
    return "not in the shape class";
  if (!formKeepsInstance(conv, options))
    return "no residual-class instance for its configuration";
  return nullptr;
}

bool isWinogradLoadReader(WinogradConvOp conv, OpOperand &use,
                          const RocMlirChannelsLastOptions &options) {
  return winogradLoadRefusal(conv, use, options) == nullptr;
}

// An edge's producer: a convolution kernel dispatch, a Winograd conv or a
// carrier, and the result it stores.
using Producer = std::pair<Operation *, unsigned>;

// The tensors of main_graph to store channels-last, in block order: the
// largest set of candidates (isProducer, isChannelsLastType) in
// which every tensor is read only by inputs of convolution kernels and by
// carriers whose result is in the set, and every carrier in the set reads a
// tensor of the set. Found by removing tensors that break the rule until none
// does.
SmallVector<Producer, 0>
qualifyingResults(ModuleOp module, int64_t minSpatial,
                  const RocMlirChannelsLastOptions &options,
                  llvm::raw_ostream *log = nullptr) {
  SmallVector<Producer, 0> chosen;
  if (minSpatial <= 0)
    return chosen;
  auto mainGraph = module.lookupSymbol<func::FuncOp>("main_graph");
  if (!mainGraph || mainGraph.getBody().empty())
    return chosen;
  KernelIndex kernels(module);
  llvm::DenseSet<Value> set;
  for (Operation &op : mainGraph.getBody().front())
    for (OpResult result : op.getResults())
      if (isChannelsLastType(result.getType(), minSpatial, options) &&
          isProducer(&op, result.getResultNumber(), kernels, options))
        set.insert(result);

  // Why `result` cannot stay in the set, and the op that says so; no reason
  // when it can.
  struct Blocker {
    const char *why = nullptr;
    Operation *op = nullptr;
  };
  auto blocker = [&](OpResult result) -> Blocker {
    Operation *producer = result.getOwner();
    if (result.use_empty())
      return {"no reader", producer};
    if (Value carried = carrierInput(producer);
        carried && !set.contains(carried))
      return {"carrier of a channels-first tensor", producer};
    // A Winograd conv reads its residual in the layout it stores.
    if (auto conv = dyn_cast<WinogradConvOp>(producer);
        conv && conv.getResidual() && !set.contains(conv.getResidual()))
      return {"residual is channels-first", producer};
    for (OpOperand &use : result.getUses()) {
      Operation *owner = use.getOwner();
      if (carrierInput(owner)) {
        if (use.getOperandNumber() == 1 /*ctx, carried tensor*/ &&
            set.contains(owner->getResult(0)))
          continue;
        return {"reader does not carry it", owner};
      }
      if (auto conv = dyn_cast<WinogradConvOp>(owner)) {
        if (owner == producer)
          return {"reader is its producer", owner};
        if (conv.getResidual() && &use == &conv.getResidualMutable()[0]) {
          // The residual: read channels-last when the result is stored so.
          if (set.contains(conv->getResult(0)))
            continue;
          return {"residual of a channels-first result", owner};
        }
        if (const char *why = winogradLoadRefusal(conv, use, options))
          return {why, owner};
        continue;
      }
      auto reader = dyn_cast<RocMlirOp>(owner);
      if (!reader || owner == producer || !isConvKernelOf(reader, kernels))
        return {"reader is not a convolution kernel", owner};
      // Only an input; an outs operand would be written in place.
      unsigned operand = use.getOperandNumber();
      unsigned firstInput = reader.getInputs().getBeginOperandIndex();
      if (operand < firstInput ||
          operand >= firstInput + reader.getInputs().size())
        return {"reader writes it", owner};
      func::FuncOp readerKernel = kernels.kernelOf(reader);
      if (readerKernel.getArgumentTypes()[operand - firstInput] !=
          result.getType())
        return {"reader kernel argument type", owner};
    }
    return {};
  };
  auto holds = [&](OpResult result) { return blocker(result).why == nullptr; };
  for (bool changed = true; changed;) {
    changed = false;
    for (Operation &op : mainGraph.getBody().front())
      for (OpResult result : op.getResults())
        if (set.contains(result) && !holds(result)) {
          set.erase(result);
          changed = true;
        }
  }
  for (Operation &op : mainGraph.getBody().front())
    for (OpResult result : op.getResults())
      if (set.contains(result))
        chosen.push_back({&op, result.getResultNumber()});
  if (!log)
    return chosen;

  // The tensors a convolution reads (a conv kernel's input, a Winograd conv's
  // input) that stay channels-first, by reason: where the chains end.
  auto nameOf = [&](Operation *op) {
    if (auto dispatch = dyn_cast<RocMlirOp>(op)) {
      // The kernel's fused ops: its name without the trailing index.
      StringRef name = dispatch.getKernel();
      return ("@" + name.take_front(name.rfind('_'))).str();
    }
    return op->getName().getStringRef().str();
  };
  auto feedsConv = [&](OpResult result) {
    return llvm::any_of(result.getUses(), [&](OpOperand &use) {
      if (auto conv = dyn_cast<WinogradConvOp>(use.getOwner()))
        return &use == &conv.getInputMutable();
      auto reader = dyn_cast<RocMlirOp>(use.getOwner());
      return reader && isConvKernelOf(reader, kernels);
    });
  };
  unsigned channelsLast = 0, channelsFirst = 0;
  llvm::StringMap<unsigned> reasons;
  for (Operation &op : mainGraph.getBody().front())
    for (OpResult result : op.getResults()) {
      // Activations only: filters are constants, destinations are empties.
      auto type = dyn_cast<RankedTensorType>(result.getType());
      if (!type || type.getRank() != 4 ||
          isa<ConstantOp, tensor::EmptyOp>(op) || !feedsConv(result))
        continue;
      if (set.contains(result)) {
        ++channelsLast;
        continue;
      }
      ++channelsFirst;
      std::string reason;
      if (!isChannelsLastType(result.getType(), minSpatial, options))
        reason = "type (element type, channels or size): " + nameOf(&op);
      else if (!isProducer(&op, result.getResultNumber(), kernels, options))
        reason = "producer " + nameOf(&op);
      else if (Blocker b = blocker(result); b.why)
        reason = std::string(b.why) + ": " + nameOf(b.op);
      else
        reason = "left the set with a neighbour: " + nameOf(&op);
      ++reasons[reason];
    }
  *log << "[channels-last] conv inputs: " << channelsLast << " channels-last, "
       << channelsFirst << " channels-first\n";
  std::vector<std::pair<unsigned, std::string>> sorted;
  for (const auto &entry : reasons)
    sorted.emplace_back(entry.second, entry.first().str());
  llvm::sort(sorted, [](const auto &a, const auto &b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  for (const auto &[count, reason] : sorted)
    *log << "[channels-last]   " << count << " x " << reason << "\n";
  return chosen;
}

// The pads of a carrier pad for its channels-last tensor: begin and end pads
// of [N, C, H, W] reordered to [N, H, W, C]. One copy per original constant.
ConstantOp permutedPads(ConstantOp pads,
                        llvm::DenseMap<Operation *, ConstantOp> &copies) {
  ConstantOp &copy = copies[pads.getOperation()];
  if (copy)
    return copy;
  auto type = cast<RankedTensorType>(pads.getResult().getType());
  FailureOr<DenseElementsAttr> data = readConstantData(pads, type);
  if (failed(data))
    return nullptr;
  auto range = data->getValues<int64_t>();
  SmallVector<int64_t, 8> values(range.begin(), range.end());
  SmallVector<int64_t, 8> permutedValues;
  for (int64_t half : {0, 4})
    for (int64_t axis : kToNhwc)
      permutedValues.push_back(values[half + axis]);
  OpBuilder builder(pads);
  copy = ConstantOp::create(
      builder, pads.getLoc(), type,
      DenseElementsAttr::get(type, ArrayRef<int64_t>(permutedValues)));
  return copy;
}

// A reader argument the rewrite stored NHWC, and the NCHW view of it that
// the reader's body uses: the transpose of the argument, or of the nearest
// upsample of the argument (commuteNearestView).
struct NhwcArgument {
  RocMlirOp reader;
  BlockArgument argument;
  Value nchwView;
};

// A kernel that absorbed a nearest integer upsample reads its argument
// through the repeat view FuseRocMlirAnchor builds:
//   expand_shape [[0], [1], [2, 3], [4, 5]] -> hip.expand -> collapse_shape
// (a spatial axis with scale 1 keeps a single-index group). `back` is the
// NCHW transpose of an NHWC argument and that view is its only user: rebuild
// the view on the NHWC argument ([[0], [1, 2], [3, 4], [5]]) and transpose
// its result instead, so the convolution's input is again the transpose of
// an NHWC tensor (and can take a KYXC filter), and the view repeats whole
// channel vectors. The view moves no element between channels, so the two
// orders give the same tensor. Returns the new transpose, or null when
// `back` is not read that way.
Value commuteNearestView(OpBuilder &builder, TransposeOp back) {
  Value nchw = back.getResult(0);
  if (!nchw.hasOneUse())
    return nullptr;
  auto split = dyn_cast<tensor::ExpandShapeOp>(*nchw.user_begin());
  if (!split || !split.getResult().hasOneUse() ||
      !split.getResultType().hasStaticShape())
    return nullptr;
  auto expand = dyn_cast<ExpandOp>(*split.getResult().user_begin());
  if (!expand || expand.getInput() != split.getResult() ||
      expand->getNumResults() != 1 || !expand->getResult(0).hasOneUse())
    return nullptr;
  auto collapse =
      dyn_cast<tensor::CollapseShapeOp>(*expand->getResult(0).user_begin());
  auto wide = dyn_cast<RankedTensorType>(expand->getResult(0).getType());
  if (!collapse || !wide || !wide.hasStaticShape() ||
      collapse.getResultType().getRank() != 4)
    return nullptr;
  SmallVector<ReassociationIndices, 4> groups = split.getReassociationIndices();
  // Only H and W are repeated: N and C keep one index each.
  if (groups.size() != 4 || groups[0].size() != 1 || groups[1].size() != 1 ||
      collapse.getReassociationIndices() != groups)
    return nullptr;

  // The split axes in NHWC order, and the groups renumbered to match.
  SmallVector<int64_t, 6> order;
  SmallVector<ReassociationIndices, 4> nhwcGroups;
  for (int64_t axis : kToNhwc) {
    ReassociationIndices group;
    for (int64_t index : groups[axis]) {
      group.push_back(order.size());
      order.push_back(index);
    }
    nhwcGroups.push_back(std::move(group));
  }
  RankedTensorType splitType = permuted(split.getResultType(), order);
  RankedTensorType wideType = permuted(wide, order);
  RankedTensorType outType = permuted(collapse.getResultType(), kToNhwc);

  Location loc = split.getLoc();
  builder.setInsertionPoint(split);
  SmallVector<OpFoldResult> splitDims;
  for (int64_t dim : splitType.getShape())
    splitDims.push_back(builder.getIndexAttr(dim));
  Value nhwcSplit = tensor::ExpandShapeOp::create(
      builder, loc, splitType, back.getInput(), nhwcGroups, splitDims);
  auto shapeType = RankedTensorType::get({static_cast<int64_t>(order.size())},
                                         builder.getI64Type());
  Value shape = arith::ConstantOp::create(
      builder, loc, shapeType,
      DenseIntElementsAttr::get(shapeType, wideType.getShape()));
  Value init = tensor::EmptyOp::create(builder, loc, wideType.getShape(),
                                       wideType.getElementType());
  Value nhwcWide =
      ExpandOp::create(builder, loc, expand.getCtx(), nhwcSplit, shape, init)
          ->getResult(0);
  Value nhwcOut = tensor::CollapseShapeOp::create(builder, loc, outType,
                                                  nhwcWide, nhwcGroups);
  Value view = createTranspose(builder, loc, expand.getCtx(), nhwcOut, kToNchw);
  collapse.getResult().replaceAllUsesWith(view);

  // The old view, and what only it used.
  SmallVector<Value, 3> leftovers;
  for (Value operand : expand->getOperands())
    if (operand != split.getResult() && operand != expand.getCtx())
      leftovers.push_back(operand);
  leftovers.push_back(back.getOutput());
  leftovers.push_back(back.getCtx());
  collapse->erase();
  expand->erase();
  split->erase();
  back->erase();
  for (Value leftover : leftovers)
    if (Operation *def = leftover.getDefiningOp();
        def && leftover.use_empty() &&
        isa<arith::ConstantOp, tensor::EmptyOp, ub::PoisonOp>(def))
      def->erase();
  return view;
}

void rewrite(Operation *producer, unsigned index, bool commuteViews,
             SmallVectorImpl<NhwcArgument> &nhwcArguments,
             llvm::DenseMap<Operation *, ConstantOp> &padCopies) {
  OpResult result = producer->getResult(index);
  auto nchw = cast<RankedTensorType>(result.getType());
  RankedTensorType nhwc = permuted(nchw, kToNhwc);
  OpBuilder builder(producer);
  Value init = tensor::EmptyOp::create(builder, producer->getLoc(),
                                       nhwc.getShape(), nhwc.getElementType());

  if (auto conv = dyn_cast<WinogradConvOp>(producer)) {
    // The Winograd conv stores channels-last itself.
    conv.setOutputNhwcAttr(builder.getBoolAttr(true));
    conv.getOutputMutable().assign(init);
  } else if (auto pad = dyn_cast<PadOp>(producer)) {
    // A carrier pads the tensor in the order it is stored: only the pads
    // move. Its input is a tensor of the set, retyped as that edge.
    ConstantOp oldPads = carrierPads(pad);
    ConstantOp pads = permutedPads(oldPads, padCopies);
    assert(pads && "carrier pads were readable when the edge was chosen");
    pad.getPadsMutable().assign(pads.getResult());
    if (oldPads->use_empty()) {
      padCopies.erase(oldPads.getOperation());
      oldPads->erase();
    }
    if (auto lower = pad.getStaticLowerPads()) {
      SmallVector<int64_t, 4> permutedLower;
      for (int64_t axis : kToNhwc)
        permutedLower.push_back((*lower)[axis]);
      pad.setStaticLowerPadsAttr(builder.getDenseI64ArrayAttr(permutedLower));
    }
    pad.getOutputMutable().assign(init);
  } else if (auto resize = dyn_cast<ResizeOp>(producer)) {
    // A carrier resize resamples the tensor in the order it is stored: the
    // kernel finds H and W as the extents that change. Only the per-axis
    // scales follow the axes.
    if (ArrayAttr scales = resize.getScalesAttr()) {
      SmallVector<Attribute, 4> permutedScales;
      for (int64_t axis : kToNhwc)
        permutedScales.push_back(scales[axis]);
      resize.setScalesAttr(builder.getArrayAttr(permutedScales));
    }
    resize.getOutputMutable().assign(init);
  } else if (auto pool = dyn_cast<PoolOp>(producer)) {
    // A carrier pool reduces the same windows on the tensor as it is stored:
    // the channels-last kernel. Its window attributes are spatial and stay.
    pool.setChannelsLastAttr(builder.getI64IntegerAttr(1));
    pool.getOutputsMutable().assign(init);
  } else {
    // Producer kernel: return the NHWC transpose, into a fresh NHWC
    // destination.
    auto dispatch = cast<RocMlirOp>(producer);
    func::FuncOp kernel = getKernel(dispatch);
    auto ret = cast<func::ReturnOp>(kernel.getBody().front().getTerminator());
    builder.setInsertionPoint(ret);
    Value transposed =
        createTranspose(builder, ret.getLoc(), kernelContext(kernel, builder),
                        ret.getOperand(index), kToNhwc);
    ret->setOperand(index, transposed);
    kernel.setType(builder.getFunctionType(kernel.getArgumentTypes(),
                                           ret.getOperandTypes()));
    dispatch.getOutputsMutable()[index].set(init);
  }
  result.setType(nhwc);

  // Readers: take the NHWC tensor and view it back as NCHW first thing.
  // Rewritten arguments are tracked by identity, not recognised by their type:
  // when C == H == W the NHWC type equals the NCHW one.
  llvm::SmallDenseSet<Value, 4> rewritten;
  for (OpOperand &use : llvm::make_early_inc_range(result.getUses())) {
    if (auto conv = dyn_cast<WinogradConvOp>(use.getOwner())) {
      // The Winograd conv loads channels-last itself. As a residual the
      // tensor follows the conv's output layout (the conv's result is in the
      // set too), with no attribute of its own.
      if (&use == &conv.getInputMutable())
        conv.setInputNhwcAttr(builder.getBoolAttr(true));
      continue;
    }
    auto reader = dyn_cast<RocMlirOp>(use.getOwner());
    if (!reader)
      continue; // a carrier reads the tensor as it is stored
    unsigned arg =
        use.getOperandNumber() - reader.getInputs().getBeginOperandIndex();
    func::FuncOp readerKernel = getKernel(reader);
    BlockArgument argument = readerKernel.getArgument(arg);
    if (!rewritten.insert(argument).second)
      continue; // already rewritten through another use of the same value
    argument.setType(nhwc);
    Block &body = readerKernel.getBody().front();
    // At the top of the body, so the view dominates every use.
    builder.setInsertionPointToStart(&body);
    Value context = ub::PoisonOp::create(
        builder, readerKernel.getLoc(), ContextType::get(builder.getContext()));
    Value back = createTranspose(builder, readerKernel.getLoc(), context,
                                 argument, kToNchw);
    argument.replaceAllUsesExcept(back, back.getDefiningOp());
    readerKernel.setType(builder.getFunctionType(
        body.getArgumentTypes(), readerKernel.getResultTypes()));
    if (commuteViews)
      if (Value view = commuteNearestView(
              builder, cast<TransposeOp>(back.getDefiningOp())))
        back = view;
    nhwcArguments.push_back({reader, argument, back});
  }
}

// Passes the filter of `reader`'s convolution OHWI when the convolution reads
// `nchwView` (the view of an argument stored NHWC) as its input and the
// filter is a readable constant
// argument the convolution alone uses. `copies` holds one OHWI copy per
// original constant across readers. Returns whether it did.
bool storeFilterOhwi(RocMlirOp reader, Value nchwView, bool memorySources,
                     llvm::DenseMap<Operation *, ConstantOp> &copies) {
  func::FuncOp kernel = getKernel(reader);
  SoleConv conv = getSoleConv(kernel);
  if (!conv)
    return false;
  if (conv.input != nchwView)
    return false;
  auto filter = dyn_cast<BlockArgument>(conv.weights);
  Block &body = kernel.getBody().front();
  if (!filter || filter.getOwner() != &body || !filter.hasOneUse() ||
      filter.getArgNumber() >= reader.getInputs().size())
    return false;
  auto oihw = dyn_cast<RankedTensorType>(filter.getType());
  if (!oihw || oihw.getRank() != 4 || !oihw.hasStaticShape())
    return false;
  unsigned operand =
      reader.getInputs().getBeginOperandIndex() + filter.getArgNumber();
  auto constant = reader->getOperand(operand).getDefiningOp<ConstantOp>();
  if (!constant)
    return false;
  ConstantOp &ohwi = copies[constant.getOperation()];
  if (!ohwi) {
    FailureOr<DenseElementsAttr> data =
        transposeOihwToOhwi(constant, oihw, memorySources);
    if (failed(data)) {
      copies.erase(constant.getOperation());
      return false;
    }
    OpBuilder builder(constant);
    ohwi = ConstantOp::create(builder, constant.getLoc(),
                              cast<RankedTensorType>(data->getType()), *data);
    if (auto name = constant.getSourceNameAttr())
      ohwi.setSourceNameAttr(name);
  }
  auto ohwiType = cast<RankedTensorType>(ohwi.getResult().getType());
  reader->setOperand(operand, ohwi.getResult());
  if (constant->use_empty()) {
    if (auto order = constant.getSerializationOrderAttr())
      ohwi.setSerializationOrderAttr(order);
    copies.erase(constant.getOperation());
    constant->erase();
  }

  filter.setType(ohwiType);
  OpBuilder builder(kernel.getContext());
  builder.setInsertionPointToStart(&body);
  Value context = ub::PoisonOp::create(builder, kernel.getLoc(),
                                       ContextType::get(builder.getContext()));
  // OHWI -> OIHW is the same permutation as NHWC -> NCHW.
  Value back =
      createTranspose(builder, kernel.getLoc(), context, filter, kToNchw);
  filter.replaceAllUsesExcept(back, back.getDefiningOp());
  kernel.setType(builder.getFunctionType(body.getArgumentTypes(),
                                         kernel.getResultTypes()));
  return true;
}

// The input of the convolution of `kernel` when it is the NCHW view of a
// channels-last argument: hip.transpose {perm = [0, 3, 1, 2]} of a block
// argument, of a type the pass stores channels-last. The anchor fusion builds
// that form from a Transpose of the model in front of the convolution. Null
// otherwise, and for a 1x1 filter, which is the same bytes in both orders.
Value modelNchwView(func::FuncOp kernel, int64_t minSpatial,
                    const RocMlirChannelsLastOptions &options) {
  SoleConv conv = getSoleConv(kernel);
  if (!conv)
    return nullptr;
  auto filter = dyn_cast<RankedTensorType>(conv.weights.getType());
  if (!filter || filter.getRank() != 4 ||
      (filter.getDimSize(2) == 1 && filter.getDimSize(3) == 1))
    return nullptr;
  auto view = conv.input.getDefiningOp<TransposeOp>();
  if (!view || !isa<BlockArgument>(view.getInput()) ||
      view.getPerm() != Builder(view.getContext()).getI64ArrayAttr(kToNchw) ||
      !isChannelsLastType(conv.input.getType(), minSpatial, options))
    return nullptr;
  return conv.input;
}

class RocMlirChannelsLastPass
    : public impl::RocMlirChannelsLastPassBase<RocMlirChannelsLastPass> {
public:
  using RocMlirChannelsLastPassBase::RocMlirChannelsLastPassBase;

  void runOnOperation() override {
    RocMlirChannelsLastOptions options;
    options.kyxcFilters = kyxc;
    options.memorySources = memorySources;
    options.accelTypes.assign(accelTypes.begin(), accelTypes.end());
    options.vectorBytes = vectorBytes;
    options.winogradStore = winogradStore;
    options.padCarrier = padCarrier;
    options.resizeCarrier = resizeCarrier;
    options.poolCarrier = poolCarrier;
    const ConvLayoutParams &params = findConvLayoutParams(layoutParams);
    options.instanceParams = &params;
    options.winogradLoad = winogradLoadRule(params, winogradLoad);
    options.winogradViewLoad = winogradViewLoad;
    options.verbose = verbose;
    options.commuteViews = commuteViews;
    applyRocMlirChannelsLast(getOperation(), minSpatial, options);
  }
};

} // namespace

SmallVector<std::string>
applyRocMlirChannelsLast(ModuleOp module, int64_t minSpatial,
                         const RocMlirChannelsLastOptions &options) {
  SmallVector<Producer, 0> chosen = qualifyingResults(
      module, minSpatial, options, options.verbose ? &llvm::errs() : nullptr);
  SmallVector<NhwcArgument, 0> nhwcArguments;
  llvm::DenseMap<Operation *, ConstantOp> padCopies;
  for (auto [producer, index] : chosen)
    rewrite(producer, index, options.commuteViews, nhwcArguments, padCopies);

  SmallVector<std::string> kyxcKernels;
  if (!options.kyxcFilters)
    return kyxcKernels;
  llvm::DenseMap<Operation *, ConstantOp> copies;
  for (NhwcArgument &nhwc : nhwcArguments) {
    std::string name = nhwc.reader.getKernel().str();
    // A reader holds one conv, so at most one of its arguments is its input.
    if (llvm::is_contained(kyxcKernels, name))
      continue;
    if (storeFilterOhwi(nhwc.reader, nhwc.nchwView, options.memorySources,
                        copies))
      kyxcKernels.push_back(std::move(name));
  }

  // The same for the convolutions that read a channels-last tensor of the
  // model (a filter stored OHWI above is no block argument and is not taken
  // again). The layout is off at min-spatial 0.
  auto mainGraph = module.lookupSymbol<func::FuncOp>("main_graph");
  if (minSpatial <= 0 || !mainGraph || mainGraph.getBody().empty())
    return kyxcKernels;
  KernelIndex kernels(module);
  for (auto dispatch : mainGraph.getBody().front().getOps<RocMlirOp>()) {
    if (!isConvKernelOf(dispatch, kernels))
      continue;
    Value view = modelNchwView(kernels.kernelOf(dispatch), minSpatial, options);
    if (view && storeFilterOhwi(dispatch, view, options.memorySources, copies))
      kyxcKernels.push_back(dispatch.getKernel().str());
  }
  return kyxcKernels;
}

} // namespace mlir::hip
