#include "HipToXIRUtils.h"
#include "hip/Conversion/HipToXIR/Passes.h"

#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::hip {
using namespace mlir;
namespace {

LogicalResult validateFunction(func::FuncOp function) {
  if (function.isExternal() || !llvm::hasSingleElement(function.getBody()))
    return function.emitError(
        "HipToXIR requires a defined, single-block function");
  if (function.getNumArguments() == 0 ||
      !isa<hip::ContextType>(function.getArgument(0).getType()))
    return function.emitError(
        "HipToXIR requires !hip.context as the first argument");
  return success();
}

class HipToXIRPass : public PassWrapper<HipToXIRPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HipToXIRPass)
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
    for (Operation &operation : converted->getBody()->getOperations()) {
      auto function = dyn_cast<func::FuncOp>(&operation);
      if (!function) {
        operation.emitError("HipToXIR expects only extracted func.func "
                            "subgraphs at module scope");
        return signalPassFailure();
      }
      if (failed(validateFunction(function)))
        return signalPassFailure();
    }
    converted->walk([&](Operation *operation) {
      if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames"))
        for (Attribute name : names) {
          if (auto text = dyn_cast<StringAttr>(name))
            state.names.insert(text.getValue());
          else if (auto aliases = dyn_cast<ArrayAttr>(name))
            for (Attribute alias : aliases)
              if (auto text = dyn_cast<StringAttr>(alias))
                state.names.insert(text.getValue());
        }
    });
    RewritePatternSet patterns(&getContext());
    populateConstantConversionPatterns(patterns, state);
    populateConvConversionPatterns(patterns, state);
    populatePoolConversionPatterns(patterns, state);
    populateResizeConversionPatterns(patterns, state);
    populateElementwiseConversionPatterns(patterns, state);
    populateActivationConversionPatterns(patterns, state);
    populateMatmulConversionPatterns(patterns, state);
    populateNormalizationConversionPatterns(patterns, state);
    populateReductionConversionPatterns(patterns, state);
    populatePadConversionPatterns(patterns, state);
    populateShapeConversionPatterns(patterns, state);
    populateQdqConversionPatterns(patterns, state);
    populateTransposeConversionPatterns(patterns, state);
    populateConcatConversionPatterns(patterns, state);
    GreedyRewriteConfig config;
    config.setUseTopDownTraversal(true);
    config.enableFolding(false);
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    if (failed(applyPatternsGreedily(*converted, std::move(patterns), config)))
      return signalPassFailure();
    RewritePatternSet canonicalization(&getContext());
    populateXirCanonicalizationPatterns(canonicalization, state);
    if (failed(applyPatternsGreedily(*converted, std::move(canonicalization),
                                   config)))
      return signalPassFailure();
    RewritePatternSet layoutReuse(&getContext());
    populateXirLayoutReusePatterns(layoutReuse);
    if (failed(applyPatternsGreedily(*converted, std::move(layoutReuse), config)))
      return signalPassFailure();
    for (auto function : converted->getOps<func::FuncOp>()) {
      if (!function.getArgument(0).use_empty())
        continue;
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
