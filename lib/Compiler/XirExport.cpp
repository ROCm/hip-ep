#include "hip/Compiler/CompilerDriver.h"
#include "hip/Conversion/HipToXIR/Passes.h"
#include "hip/Dialect/Transforms/Passes.h"
#include "hip/Dialect/Transforms/Pipelines.h"
#include "hip/InitAllPasses.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/ToolOutputFile.h"

#include <limits>

namespace mlir::hip {
void populateLogSoftmaxConversionPatterns(mlir::RewritePatternSet &patterns,
                                          mlir::MLIRContext *context);
}

namespace {
struct ExportOrigin {
  mlir::StringAttr name;
  mlir::Type type;
  mlir::Location location;
  mlir::StringAttr sourceOperation;
};

constexpr llvm::StringLiteral exportOriginKey = "hip.xir_export.origin";

mlir::LogicalResult normalizeExportReductionAxes(mlir::ModuleOp module) {
  mlir::Builder builder(module.getContext());
  auto result = module.walk([&](mlir::Operation *operation) {
    if (operation->getName().getStringRef() != "onnx.ReduceSum" ||
        operation->getNumOperands() != 2)
      return mlir::WalkResult::advance();
    auto keepdims = operation->getAttrOfType<mlir::IntegerAttr>("keepdims");
    if (!keepdims)
      return mlir::WalkResult::advance();
    auto *constant = operation->getOperand(1).getDefiningOp();
    auto axes = constant && constant->getName().getStringRef() == "onnx.Constant"
                    ? constant->getAttrOfType<mlir::DenseIntElementsAttr>("value")
                    : mlir::DenseIntElementsAttr{};
    if (axes && axes.getType().getRank() == 1 &&
        axes.getElementType().isInteger(64) && !operation->hasAttr("axes")) {
      llvm::SmallVector<int64_t> values;
      for (const llvm::APInt &axis : axes.getValues<llvm::APInt>())
        values.push_back(axis.getSExtValue());
      operation->setAttr("axes", builder.getI64ArrayAttr(values));
      operation->eraseOperands(1);
      return mlir::WalkResult::advance();
    }
    if (keepdims.getValue().isOne()) {
      operation->removeAttr("keepdims");
      return mlir::WalkResult::advance();
    }
    operation->emitError(
        "XIR export requires constant ReduceSum axes when keepdims is not 1");
    return mlir::WalkResult::interrupt();
  });
  return mlir::failure(result.wasInterrupted());
}

llvm::SmallVector<ExportOrigin> markExportOrigins(mlir::ModuleOp module) {
  llvm::SmallVector<ExportOrigin> origins;
  mlir::Builder builder(module.getContext());
  module.walk([&](mlir::Operation *operation) {
    auto names = operation->getAttrOfType<mlir::ArrayAttr>("node.outputs");
    if (operation->getName().getDialectNamespace() != "onnx" ||
        operation->getNumResults() != 1 || !names || names.size() != 1)
      return;
    auto name = mlir::dyn_cast<mlir::StringAttr>(names[0]);
    if (!name || name.getValue().empty())
      return;
    auto metadata = builder.getDictionaryAttr({builder.getNamedAttr(
        exportOriginKey, builder.getI64IntegerAttr(origins.size()))});
    auto nodeName =
        operation->getAttrOfType<mlir::StringAttr>("onnx_node_name");
    auto location = mlir::NameLoc::get(
        nodeName && !nodeName.getValue().empty() ? nodeName : name,
        operation->getLoc());
    origins.push_back({name, operation->getResult(0).getType(), location,
                       builder.getStringAttr(operation->getName().getStringRef())});
    operation->setLoc(mlir::FusedLoc::get({operation->getLoc()}, metadata,
                                          module.getContext()));
  });
  return origins;
}

int64_t getExportOrigin(mlir::Operation *operation) {
  int64_t origin = -1;
  operation->getLoc()->walk([&](mlir::Location location) {
    auto fused = mlir::dyn_cast<mlir::FusedLoc>(location);
    auto metadata =
        fused
            ? mlir::dyn_cast_or_null<mlir::DictionaryAttr>(fused.getMetadata())
            : mlir::DictionaryAttr();
    auto identifier = metadata
                          ? metadata.getAs<mlir::IntegerAttr>(exportOriginKey)
                          : mlir::IntegerAttr();
    if (!identifier)
      return mlir::WalkResult::advance();
    if (origin >= 0 && origin != identifier.getInt()) {
      origin = -1;
      return mlir::WalkResult::interrupt();
    }
    origin = identifier.getInt();
    return mlir::WalkResult::advance();
  });
  return origin;
}

void restoreExportNames(mlir::ModuleOp module,
                        llvm::ArrayRef<ExportOrigin> origins) {
  llvm::SmallVector<llvm::SmallVector<mlir::Operation *>> candidates(
      origins.size());
  llvm::StringMap<unsigned> occurrences;
  for (const auto &origin : origins)
    ++occurrences[origin.name.getValue()];
  module.walk([&](mlir::Operation *operation) {
    int64_t origin = getExportOrigin(operation);
    if (origin < 0 || static_cast<size_t>(origin) >= origins.size() ||
        operation->getNumResults() != 1 ||
        operation->getResult(0).getType() != origins[origin].type)
      return;
    if (llvm::any_of(operation->getResult(0).getUsers(),
                     [&](mlir::Operation *user) {
                       return getExportOrigin(user) != origin;
                     }))
      candidates[origin].push_back(operation);
  });
  mlir::Builder builder(module.getContext());
  for (size_t index = 0; index < origins.size(); ++index) {
    if (candidates[index].size() != 1 ||
        occurrences[origins[index].name.getValue()] != 1)
      continue;
    candidates[index][0]->setAttr(
        "ResultNames",
        builder.getArrayAttr({builder.getArrayAttr({origins[index].name})}));
  }
  module.walk([&](mlir::Operation *operation) {
    int64_t origin = getExportOrigin(operation);
    if (origin >= 0 && static_cast<size_t>(origin) < origins.size())
      operation->setLoc(mlir::FusedLoc::get(
          {origins[origin].location},
          builder.getDictionaryAttr({
              builder.getNamedAttr(exportOriginKey,
                                   builder.getI64IntegerAttr(origin)),
              builder.getNamedAttr("hip.xir_export.source_operation",
                                   origins[origin].sourceOperation),
              builder.getNamedAttr("hip.xir_export.source_type",
                                   mlir::TypeAttr::get(origins[origin].type))}),
          module.getContext()));
  });
  if (!origins.empty())
    module->setAttr("xmc.result_names_available", builder.getUnitAttr());
}

mlir::LogicalResult materializePackedInitializers(
    mlir::ModuleOp module,
    const std::vector<hip::compiler::XirExportInitializer> &initializers) {
  llvm::StringMap<const hip::compiler::XirExportInitializer *> snapshots;
  for (const auto &initializer : initializers) {
    if (initializer.name.empty() ||
        !snapshots.try_emplace(initializer.name, &initializer).second)
      return module.emitError("XIR export requires unique initializer names");
  }
  llvm::StringMap<unsigned> occurrences;
  module.walk([&](mlir::Operation *operation) {
    if (operation->getName().getStringRef() != "onnx.Constant")
      return;
    auto names = operation->getAttrOfType<mlir::ArrayAttr>("node.outputs");
    if (names && names.size() == 1)
      if (auto name = mlir::dyn_cast<mlir::StringAttr>(names[0]))
        ++occurrences[name.getValue()];
  });
  auto result = module.walk([&](mlir::Operation *operation) {
    if (operation->getName().getStringRef() != "onnx.Constant" ||
        !operation->hasAttr("location"))
      return mlir::WalkResult::advance();
    auto reject = [&]() {
      operation->emitError("XIR export requires a matching typed initializer "
                           "snapshot for location-backed constants");
      return mlir::WalkResult::interrupt();
    };
    auto names = operation->getAttrOfType<mlir::ArrayAttr>("node.outputs");
    if (!names || names.size() != 1 || operation->getNumResults() != 1)
      return reject();
    auto name = mlir::dyn_cast<mlir::StringAttr>(names[0]);
    auto location = operation->getAttrOfType<mlir::StringAttr>("location");
    auto size = operation->getAttrOfType<mlir::IntegerAttr>("size");
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(operation->getResult(0).getType());
    auto snapshot = name ? snapshots.lookup(name.getValue()) : nullptr;
    if (!snapshot || occurrences.lookup(name.getValue()) != 1 || !location ||
        location.getValue() != "*/_ORT_MEM_ADDR_/*" || !size ||
        size.getInt() < 0 || !type || !type.hasStaticShape() || type.getEncoding() ||
        type.getShape() != llvm::ArrayRef<int64_t>(snapshot->shape))
      return reject();
    auto storage = mlir::dyn_cast<mlir::IntegerType>(type.getElementType());
    bool isUnsigned = snapshot->storage == hip::compiler::XirPackedStorage::UInt4;
    if (!storage || storage.getWidth() != 8 || storage.isUnsigned() != isUnsigned)
      return reject();
    int64_t elements = 1;
    for (int64_t dimension : snapshot->shape) {
      if (dimension <= 0 ||
          elements > std::numeric_limits<int64_t>::max() / dimension)
        return reject();
      elements *= dimension;
    }
    uint64_t packedSize = static_cast<uint64_t>(elements / 2 + elements % 2);
    if (packedSize != snapshot->data.size() ||
        packedSize != static_cast<uint64_t>(size.getInt()) ||
        static_cast<uint64_t>(elements) > std::numeric_limits<size_t>::max())
      return reject();
    for (auto &use : operation->getResult(0).getUses()) {
      auto *user = use.getOwner();
      if (user->getName().getStringRef() != "onnx.DequantizeLinear" ||
          (use.getOperandNumber() != 0 && use.getOperandNumber() != 2))
        return reject();
    }
    std::vector<char> expanded(static_cast<size_t>(elements));
    for (size_t index = 0; index < expanded.size(); ++index) {
      uint8_t nibble = (snapshot->data[index / 2] >> ((index % 2) * 4)) & 15;
      expanded[index] = static_cast<char>(
          isUnsigned || nibble < 8 ? nibble : nibble | 0xf0);
    }
    operation->setAttr("value", mlir::DenseElementsAttr::getFromRawBuffer(
                                   type, llvm::ArrayRef<char>(expanded)));
    operation->removeAttr("location");
    operation->removeAttr("offset");
    operation->removeAttr("size");
    return mlir::WalkResult::advance();
  });
  return mlir::failure(result.wasInterrupted());
}
}

bool hip::compiler::CompilerDriver::exportXir(llvm::StringRef inputMlir,
                                              const std::string &outputPath,
                                              std::string &errorMessage,
                                              const std::vector<XirExportInitializer> &initializers) {
  errorMessage.clear();
  registerAllPasses();
  dispatchPluginRegistrationsOnce();
  mlir::MLIRContext context;
  loadAllDialects(context, OnnxDialectKind::Stub);
  llvm::raw_string_ostream diagnostics(errorMessage);
  mlir::ScopedDiagnosticHandler handler(&context,
                                        [&](mlir::Diagnostic &diagnostic) {
                                          diagnostic.print(diagnostics);
                                          diagnostics << '\n';
                                          return mlir::success();
                                        });
  auto module = mlir::parseSourceString<mlir::ModuleOp>(inputMlir, &context);
  if (!module)
    return false;
  if (!llvm::hasSingleElement(module->getBody()->getOperations()) ||
      !mlir::isa<mlir::func::FuncOp>(module->getBody()->front())) {
    errorMessage = "XIR export requires one whole-model function";
    return false;
  }
  if (mlir::failed(materializePackedInitializers(*module, initializers)))
    return false;

  module->walk([&](mlir::Operation *operation) {
    if (operation->getName().getStringRef() != "onnx.BatchNormalization")
      return;
    auto mode = operation->getAttrOfType<mlir::IntegerAttr>("training_mode");
    if (mode && !mode.getType().isSignlessInteger())
      operation->setAttr(
          "training_mode",
          mlir::IntegerAttr::get(
              mlir::IntegerType::get(&context, mode.getValue().getBitWidth()),
              mode.getValue()));
  });

  auto origins = markExportOrigins(*module);
  mlir::RewritePatternSet reductionProducers(&context);
  mlir::hip::populateLogSoftmaxConversionPatterns(reductionProducers, &context);
  mlir::GreedyRewriteConfig preparation;
  preparation.enableFolding(false);
  preparation.setRegionSimplificationLevel(
      mlir::GreedySimplifyRegionLevel::Disabled);
  if (mlir::failed(mlir::applyPatternsGreedily(
          *module, std::move(reductionProducers), preparation)))
    return false;
  if (mlir::failed(normalizeExportReductionAxes(*module)))
    return false;
  mlir::PassManager manager(&context);
  mlir::hip::buildOnnxToHipPipelineHead(manager);
  manager.addPass(mlir::hip::createInferShapesPass());
  if (mlir::failed(manager.run(*module)))
    return false;
  restoreExportNames(*module, origins);
  mlir::PassManager conversion(&context);
  conversion.addPass(mlir::hip::createConvertHipToXIRPass());
  if (mlir::failed(conversion.run(*module)) ||
      mlir::failed(mlir::verify(*module)))
    return false;

  module->walk([&](mlir::Operation *operation) {
    int64_t origin = getExportOrigin(operation);
    if (origin >= 0 && static_cast<size_t>(origin) < origins.size())
      operation->setLoc(origins[origin].location);
  });

  std::error_code error;
  llvm::ToolOutputFile output(outputPath, error, llvm::sys::fs::OF_None);
  if (error) {
    errorMessage = "Cannot open XIR output: " + error.message();
    return false;
  }
  module->print(output.os(),
                mlir::OpPrintingFlags().printGenericOpForm().enableDebugInfo());
  output.os() << '\n';
  output.os().flush();
  if (output.os().has_error()) {
    errorMessage = "Cannot write XIR output";
    output.os().clear_error();
    return false;
  }
  output.keep();
  return true;
}
