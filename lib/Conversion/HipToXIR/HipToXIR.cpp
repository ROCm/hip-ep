#include "HipToXIRUtils.h"
#include "hip/Conversion/HipToXIR/Passes.h"

#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::hip {
using namespace mlir;
namespace {

LogicalResult validateFunction(func::FuncOp function,
                               bool requireFullConversion) {
  if (function.isExternal() || !llvm::hasSingleElement(function.getBody()))
    return function.emitError(
        "HipToXIR requires a defined, single-block function");
  if (function.getNumArguments() == 0 ||
      !isa<hip::ContextType>(function.getArgument(0).getType()))
    return function.emitError(
        "HipToXIR requires !hip.context as the first argument");
  if (!requireFullConversion)
    return success();
  for (Type type : function.getArgumentTypes().drop_front())
    if (failed(checkTensor(function, type)))
      return failure();
  for (Type type : function.getResultTypes())
    if (failed(checkTensor(function, type)))
      return failure();
  for (Operation &operation : function.front()) {
    if (isa<func::ReturnOp>(operation))
      continue;
    if (operation.getNumRegions() || operation.getNumResults() != 1)
      return operation.emitError("HipToXIR supports only single-result, "
                                 "region-free tensor operations");
    if (failed(checkTensor(&operation, operation.getResult(0).getType())))
      return failure();
    if (isa<tensor::EmptyOp>(operation)) {
      for (OpOperand &use : operation.getResult(0).getUses()) {
        if (isa<tensor::InsertSliceOp>(use.getOwner()) &&
            use.getOperandNumber() == 1)
          continue;
        auto destination =
            dyn_cast<DestinationStyleOpInterface>(use.getOwner());
        if (!destination || !destination.isDpsInit(&use))
          return operation.emitError(
              "HipToXIR tensor.empty may only initialize DPS destinations");
      }
      continue;
    }
    if (isa<tensor::InsertSliceOp, hip::ConstantOp, arith::ConstantOp>(
            operation))
      continue;
    StringRef name = operation.getName().getStringRef();
    if (name != "hip.conv" && name != "hip.add" && name != "hip.mul" &&
        name != "hip.max" && name != "hip.transpose" && name != "hip.concat" &&
        name != "hip.quantize_linear" && name != "hip.dequantize_linear")
      return operation.emitError("unsupported HipToXIR operation: ") << name;
    if (failed(validateHipOperation(&operation)))
      return failure();
  }
  return success();
}

class HipToXIRPass : public PassWrapper<HipToXIRPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HipToXIRPass)
  HipToXIRPass() = default;
  HipToXIRPass(const HipToXIRPass &other) : PassWrapper(other) {}
  Option<bool> requireFullConversion{
      *this, "require-full-conversion",
      llvm::cl::desc("Reject operations that cannot be converted to XIR"),
      llvm::cl::init(false)};
  StringRef getArgument() const final { return "convert-hip-to-xir"; }
  StringRef getDescription() const final {
    return "Convert the static tensor HIP subset to XIR";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<xmc::XirDialect, func::FuncDialect>();
  }
  void runOnOperation() override {
    auto module = getOperation();
    OwningOpRef<ModuleOp> converted(cast<ModuleOp>(module->clone()));
    ConversionState state;
    state.requireFullConversion = requireFullConversion;
    for (Operation &operation : converted->getBody()->getOperations()) {
      auto function = dyn_cast<func::FuncOp>(&operation);
      if (!function) {
        operation.emitError("HipToXIR expects only extracted func.func "
                            "subgraphs at module scope");
        return signalPassFailure();
      }
      if (failed(validateFunction(function, requireFullConversion)))
        return signalPassFailure();
    }
    converted->walk([&](Operation *operation) {
      if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames"))
        for (Attribute name : names)
          if (auto text = dyn_cast<StringAttr>(name))
            state.names.insert(text.getValue());
    });
    RewritePatternSet patterns(&getContext());
    populateConstantConversionPatterns(patterns, state);
    populateConvConversionPatterns(patterns, state);
    populateElementwiseConversionPatterns(patterns, state);
    populateQdqConversionPatterns(patterns, state);
    populateTransposeConversionPatterns(patterns, state);
    populateConcatConversionPatterns(patterns, state);
    GreedyRewriteConfig config;
    config.setUseTopDownTraversal(true);
    config.enableFolding(false);
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    if (failed(applyPatternsGreedily(*converted, std::move(patterns), config)))
      return signalPassFailure();
    for (auto function : converted->getOps<func::FuncOp>()) {
      for (Operation &operation : function.front()) {
        if (requireFullConversion && !isa<func::ReturnOp>(operation) &&
            operation.getName().getDialectNamespace() != "xir") {
          operation.emitError(
              "HipToXIR conversion left an unsupported operation: ")
              << operation.getName();
          return signalPassFailure();
        }
      }
      if (!function.getArgument(0).use_empty()) {
        if (!requireFullConversion)
          continue;
        function.emitError("HipToXIR conversion left live HIP context uses");
        return signalPassFailure();
      }
      if (failed(function.eraseArgument(0)))
        return signalPassFailure();
    }
    if (failed(verify(*converted)))
      return signalPassFailure();
    module.getBodyRegion().takeBody(converted->getBodyRegion());
  }
};

}

std::unique_ptr<Pass> createConvertHipToXIRPass() {
  return std::make_unique<HipToXIRPass>();
}

void registerHipToXIRPass() { PassRegistration<HipToXIRPass>(); }

}
