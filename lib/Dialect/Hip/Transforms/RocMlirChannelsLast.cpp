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

#include "hip/Dialect/Hip/Transforms/RocMlirChannelsLast.h"
#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/SymbolTable.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>

namespace mlir::hip {
#define GEN_PASS_DEF_ROCMLIRCHANNELSLASTPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

constexpr int64_t kToNhwc[] = {0, 2, 3, 1};
constexpr int64_t kToNchw[] = {0, 3, 1, 2};

// The single 2-D, ungrouped convolution of an outlined kernel, if it has one.
ConvOp getSoleConv(func::FuncOp kernel) {
  ConvOp conv;
  WalkResult walk = kernel.walk([&](ConvOp op) {
    if (conv)
      return WalkResult::interrupt();
    conv = op;
    return WalkResult::advance();
  });
  if (walk.wasInterrupted() || !conv || conv.getGroup() != 1)
    return nullptr;
  auto type = dyn_cast<RankedTensorType>(conv.getResult(0).getType());
  if (!type || type.getRank() != 4)
    return nullptr;
  return conv;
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
  return kernel && getSoleConv(kernel) && index.hasSingleUse(kernel);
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
// float type the target runs on matrix cores, in whole bytes.
bool isAccelType(Type type, const RocMlirChannelsLastOptions &options) {
  if (!isa<FloatType>(type) || type.getIntOrFloatBitWidth() % 8 != 0)
    return false;
  std::string name;
  llvm::raw_string_ostream os(name);
  type.print(os);
  return llvm::is_contained(options.accelTypes, name);
}

// A rank-4 static tensor of an element type the target has a matrix
// instruction for, big enough for the rule, with channels that fill whole
// vector loads, that only inputs of convolution kernels read (never
// `producer` itself).
bool isChannelsLastEdge(Operation *producer, OpResult result,
                        const KernelIndex &index, int64_t minSpatial,
                        const RocMlirChannelsLastOptions &options) {
  auto type = dyn_cast<RankedTensorType>(result.getType());
  if (!type || type.getRank() != 4 || !type.hasStaticShape() ||
      !isAccelType(type.getElementType(), options) || options.vectorBytes <= 0)
    return false;
  const int64_t elementBytes = type.getElementTypeBitWidth() / 8;
  if ((type.getDimSize(1) * elementBytes) % options.vectorBytes != 0 ||
      type.getDimSize(2) * type.getDimSize(3) < minSpatial)
    return false;
  if (result.use_empty())
    return false;
  for (OpOperand &use : result.getUses()) {
    auto reader = dyn_cast<RocMlirOp>(use.getOwner());
    if (!reader || reader.getOperation() == producer ||
        !isConvKernelOf(reader, index))
      return false;
    // Only an input; an outs operand would be written in place.
    unsigned operand = use.getOperandNumber();
    unsigned firstInput = reader.getInputs().getBeginOperandIndex();
    if (operand < firstInput ||
        operand >= firstInput + reader.getInputs().size())
      return false;
    func::FuncOp readerKernel = index.kernelOf(reader);
    if (readerKernel.getArgumentTypes()[operand - firstInput] != type)
      return false;
  }
  return true;
}

// A result of a convolution kernel that qualifies as an edge.
bool qualifies(RocMlirOp dispatch, OpResult result, const KernelIndex &index,
               int64_t minSpatial, const RocMlirChannelsLastOptions &options) {
  if (!isConvKernelOf(dispatch, index))
    return false;
  func::FuncOp kernel = index.kernelOf(dispatch);
  auto ret = cast<func::ReturnOp>(kernel.getBody().front().getTerminator());
  // The kernel must compute the value it returns, not forward an argument.
  if (isa<BlockArgument>(ret.getOperand(result.getResultNumber())))
    return false;
  return isChannelsLastEdge(dispatch, result, index, minSpatial, options);
}

// The result of a Winograd convolution that it can store channels-last at no
// cost: an op in the shape class of the channels-last instances (a bias, an
// even H and W, K a multiple of 8, no residual) whose result qualifies as an
// edge. The op stays channels-first on its input.
bool qualifies(WinogradConvOp conv, const KernelIndex &index,
               int64_t minSpatial, const RocMlirChannelsLastOptions &options) {
  if (!options.winogradStore || conv->getNumResults() != 1 ||
      conv.getOutputNhwc() || !conv.getBias() || conv.getResidual())
    return false;
  auto type = dyn_cast<RankedTensorType>(conv->getResult(0).getType());
  if (!type || type.getRank() != 4 || !type.hasStaticShape() ||
      !WinogradConvOp::isResidualClass(true, type.getDimSize(2),
                                       type.getDimSize(3), type.getDimSize(1)))
    return false;
  return isChannelsLastEdge(conv, conv->getOpResult(0), index, minSpatial,
                            options);
}

// An edge's producer: a convolution kernel dispatch or a Winograd conv, and
// the result it stores.
using Producer = std::pair<Operation *, unsigned>;

SmallVector<Producer>
qualifyingResults(ModuleOp module, int64_t minSpatial,
                  const RocMlirChannelsLastOptions &options) {
  SmallVector<Producer> chosen;
  if (minSpatial <= 0)
    return chosen;
  auto mainGraph = module.lookupSymbol<func::FuncOp>("main_graph");
  if (!mainGraph || mainGraph.getBody().empty())
    return chosen;
  KernelIndex kernels(module);
  for (Operation &op : mainGraph.getBody().front()) {
    if (auto dispatch = dyn_cast<RocMlirOp>(op)) {
      for (OpResult result : dispatch->getResults())
        if (qualifies(dispatch, result, kernels, minSpatial, options))
          chosen.push_back({&op, result.getResultNumber()});
    } else if (auto conv = dyn_cast<WinogradConvOp>(op)) {
      if (qualifies(conv, kernels, minSpatial, options))
        chosen.push_back({&op, 0});
    }
  }
  return chosen;
}

// The name of an edge's producer: the kernel symbol of a dispatch, or
// "hip.winograd_conv@<n>" for the n-th Winograd conv of main_graph.
std::string producerName(Operation *producer) {
  if (auto dispatch = dyn_cast<RocMlirOp>(producer))
    return dispatch.getKernel().str();
  unsigned ordinal = 0;
  for (Operation &op : *producer->getBlock()) {
    if (&op == producer)
      break;
    ordinal += isa<WinogradConvOp>(op) ? 1 : 0;
  }
  return "hip.winograd_conv@" + std::to_string(ordinal);
}

RocMlirChannelsLastEdge describe(Operation *producer, unsigned index) {
  RocMlirChannelsLastEdge edge;
  edge.producer = producerName(producer);
  edge.result = index;
  for (Operation *user : producer->getResult(index).getUsers()) {
    std::string reader = cast<RocMlirOp>(user).getKernel().str();
    if (!llvm::is_contained(edge.readers, reader))
      edge.readers.push_back(std::move(reader));
  }
  return edge;
}

// A reader argument the rewrite stored NHWC.
struct NhwcArgument {
  RocMlirOp reader;
  BlockArgument argument;
};

void rewrite(Operation *producer, unsigned index,
             SmallVectorImpl<NhwcArgument> &nhwcArguments) {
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
    auto reader = cast<RocMlirOp>(use.getOwner());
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
    nhwcArguments.push_back({reader, argument});
  }
}

// Passes the filter of `reader`'s convolution OHWI when the convolution reads
// `argument` (stored NHWC) as its input and the filter is a readable constant
// argument the convolution alone uses. `copies` holds one OHWI copy per
// original constant across readers. Returns whether it did.
bool storeFilterOhwi(RocMlirOp reader, BlockArgument argument,
                     bool memorySources,
                     llvm::DenseMap<Operation *, ConstantOp> &copies) {
  func::FuncOp kernel = getKernel(reader);
  ConvOp conv = getSoleConv(kernel);
  if (!conv)
    return false;
  auto view = conv.getInput().getDefiningOp<TransposeOp>();
  if (!view || view.getInput() != argument)
    return false;
  auto filter = dyn_cast<BlockArgument>(conv.getWeights());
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
    applyRocMlirChannelsLast(
        getOperation(), minSpatial,
        [](const RocMlirChannelsLastEdge &) { return true; }, options);
  }
};

} // namespace

SmallVector<RocMlirChannelsLastEdge>
findRocMlirChannelsLastEdges(ModuleOp module, int64_t minSpatial,
                             const RocMlirChannelsLastOptions &options) {
  SmallVector<RocMlirChannelsLastEdge> edges;
  for (auto [dispatch, index] : qualifyingResults(module, minSpatial, options))
    edges.push_back(describe(dispatch, index));
  return edges;
}

SmallVector<std::string> applyRocMlirChannelsLast(
    ModuleOp module, int64_t minSpatial,
    llvm::function_ref<bool(const RocMlirChannelsLastEdge &)> keep,
    const RocMlirChannelsLastOptions &options) {
  // Every edge is decided before any is rewritten, as the pass does.
  SmallVector<Producer> chosen;
  for (auto [producer, index] : qualifyingResults(module, minSpatial, options))
    if (keep(describe(producer, index)))
      chosen.push_back({producer, index});
  SmallVector<NhwcArgument> nhwcArguments;
  for (auto [producer, index] : chosen)
    rewrite(producer, index, nhwcArguments);

  SmallVector<std::string> kyxcKernels;
  if (!options.kyxcFilters)
    return kyxcKernels;
  llvm::DenseMap<Operation *, ConstantOp> copies;
  for (NhwcArgument &nhwc : nhwcArguments) {
    std::string name = nhwc.reader.getKernel().str();
    // A reader holds one conv, so at most one of its arguments is its input.
    if (llvm::is_contained(kyxcKernels, name) ||
        (options.keepOihwFilter && options.keepOihwFilter(name)))
      continue;
    if (storeFilterOhwi(nhwc.reader, nhwc.argument, options.memorySources,
                        copies))
      kyxcKernels.push_back(std::move(name));
  }
  return kyxcKernels;
}

} // namespace mlir::hip
