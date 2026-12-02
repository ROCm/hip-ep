#include "hip/Conversion/HipToXIR/Passes.h"
#include "hip/Dialect/IR/HipDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "src/Dialect/xir/ir/xir_ops.hpp"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::hip::HipDialect, mlir::func::FuncDialect,
                  mlir::arith::ArithDialect, mlir::tensor::TensorDialect,
                  xmc::XirDialect>();
  mlir::hip::registerHipToXIRPass();
  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "Experimental HIP to XIR conversion\n", registry));
}
