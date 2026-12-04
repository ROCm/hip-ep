#include "hip/Compiler/CompilerDriver.h"
#include "hip/Conversion/HipToXIR/Passes.h"
#include "hip/Dialect/Transforms/Passes.h"
#include "hip/Dialect/Transforms/Pipelines.h"
#include "hip/InitAllPasses.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/ToolOutputFile.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

bool hip::compiler::CompilerDriver::exportXir(llvm::StringRef inputMlir,
                                              const std::string &outputPath,
                                              std::string &errorMessage) {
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
  auto constants = module->walk([](mlir::Operation *operation) {
    if (operation->getName().getStringRef() == "onnx.Constant" &&
        operation->hasAttr("location")) {
      operation->emitError("XIR export requires inline initializers; external "
                           "or memory-address constants are unsupported");
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  if (constants.wasInterrupted())
    return false;

  mlir::PassManager manager(&context);
  mlir::hip::buildOnnxToHipPipelineHead(manager);
  manager.addPass(mlir::hip::createInferShapesPass());
  manager.addPass(mlir::hip::createConvertHipToXIRPass());
  if (mlir::failed(manager.run(*module)) || mlir::failed(mlir::verify(*module)))
    return false;

  std::error_code error;
  llvm::ToolOutputFile output(outputPath, error, llvm::sys::fs::OF_None);
  if (error) {
    errorMessage = "Cannot open XIR output: " + error.message();
    return false;
  }
  module->print(output.os(), mlir::OpPrintingFlags().printGenericOpForm());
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
